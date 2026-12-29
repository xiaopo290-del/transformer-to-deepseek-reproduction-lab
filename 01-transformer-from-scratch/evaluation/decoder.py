from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from data.pipeline import Tokenizer
from models.transformer import TransformerModel


@torch.inference_mode()
def greedy_decode(model, encoder_inputs, encoder_inputs_mask, bos_idx, eos_idx,
                  pad_idx, max_decode_length):
    if max_decode_length < 2:
        raise ValueError('max_decode_length must include BOS and at least one prediction')
    enc_out = model.encode(encoder_inputs, encoder_inputs_mask)
    batch = encoder_inputs.size(0)
    decoder_inputs = encoder_inputs.new_full((batch, 1), bos_idx)
    finished = torch.zeros(batch, dtype=torch.bool, device=encoder_inputs.device)
    for _ in range(max_decode_length - 1):
        dec_out = model.decode(decoder_inputs, enc_out, encoder_inputs_mask)
        next_token = dec_out.logits[:, -1, :].argmax(dim=-1)
        next_token = next_token.masked_fill(finished, pad_idx)
        finished |= next_token.eq(eos_idx)
        decoder_inputs = torch.cat((decoder_inputs, next_token[:, None]), dim=1)
        if finished.all():
            break
    return decoder_inputs[:, 1:], dec_out


@torch.inference_mode()
def beam_search_decode(model, encoder_inputs, encoder_inputs_mask, bos_idx,
                       eos_idx, pad_idx, max_decode_length, beam_size=4,
                       length_penalty=0.6):
    if beam_size < 1 or max_decode_length < 2:
        raise ValueError('Invalid beam_size or max_decode_length')
    if beam_size == 1:
        return greedy_decode(model, encoder_inputs, encoder_inputs_mask, bos_idx,
                             eos_idx, pad_idx, max_decode_length)
    enc = model.encode(encoder_inputs, encoder_inputs_mask)
    device = encoder_inputs.device
    hypotheses = []
    for row in range(encoder_inputs.size(0)):
        def expand(tensor):
            if tensor is None:
                return None
            return tensor[row:row + 1].expand(beam_size, *tensor.shape[1:])

        memory = type(enc)(last_hidden_state=expand(enc.last_hidden_state),
                           padding_mask=expand(enc.padding_mask),
                           all_self_attentions=[])
        mask = expand(encoder_inputs_mask)
        sequences = encoder_inputs.new_full((beam_size, 1), bos_idx)
        scores = torch.full((beam_size,), -torch.inf, device=device)
        scores[0] = 0.0
        lengths = torch.zeros(beam_size, dtype=torch.long, device=device)
        finished = torch.zeros(beam_size, dtype=torch.bool, device=device)
        for _ in range(max_decode_length - 1):
            logits = model.decode(sequences, memory, mask).logits[:, -1, :]
            log_probs = logits.float().log_softmax(dim=-1)
            log_probs.masked_fill_(finished[:, None], -torch.inf)
            log_probs[:, pad_idx] = torch.where(finished, 0.0, log_probs[:, pad_idx])
            candidates = scores[:, None] + log_probs
            new_lengths = lengths + (~finished).long()
            penalty = ((5.0 + new_lengths.float()) / 6.0).pow(length_penalty)
            ranked = candidates / penalty[:, None]
            indices = ranked.flatten().topk(beam_size).indices
            vocab = candidates.size(1)
            parents = indices // vocab
            tokens = indices % vocab
            scores = candidates.flatten()[indices]
            lengths = new_lengths[parents]
            sequences = torch.cat((sequences[parents], tokens[:, None]), dim=1)
            finished = finished[parents] | tokens.eq(eos_idx)
            if finished.all():
                break
        hypotheses.append(sequences[0, 1:1 + int(lengths[0].item())])
    predictions = pad_sequence(hypotheses, batch_first=True, padding_value=pad_idx)
    # Replay only the winning beam prefixes so attention maps align row-for-row with outputs.
    bos = predictions.new_full((predictions.size(0), 1), bos_idx)
    prefix = torch.cat((bos, predictions[:, :-1]), dim=1)
    return predictions, model.decode(prefix, enc, encoder_inputs_mask)


def load_inference_model(config, checkpoint, device):
    data, paths = config['data'], config['paths']
    tokenizer = Tokenizer.from_vocab_file(
        paths['vocab_file'], min_freq=data['min_freq'],
        max_length=data['max_length'], special_tokens=data['special_tokens'])
    config['model']['vocab_size'] = tokenizer.vocab_size
    path = checkpoint or Path(paths['checkpoint_dir']) / 'best.ckpt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    saved_model = state.get('config', {}).get('model', {})
    if ('norm_first' in saved_model and
            saved_model['norm_first'] != config['model']['norm_first']):
        raise ValueError('Checkpoint and config have different norm_first settings')
    model = TransformerModel(config)
    weights = state['model_state_dict'] if 'model_state_dict' in state else state['model']
    model.load_state_dict(weights)
    return model.to(device).eval(), tokenizer


def encode_sources(tokenizer, rows, config, device):
    add = config['data']['add_bos_eos_to_encoder']
    try:
        ids, mask = tokenizer.encode(rows, add_bos=add, add_eos=add)
    except TypeError:
        ids = None
    if ids is None or ids.ndim == 1:
        encoded = [tokenizer.encode(row, add_bos=add, add_eos=add) for row in rows]
        ids = pad_sequence([item[0].reshape(-1) for item in encoded],
                           batch_first=True, padding_value=tokenizer.pad_idx)
        mask = pad_sequence([item[1].reshape(-1) for item in encoded],
                            batch_first=True, padding_value=1.0)
    return ids.to(device), mask.to(device)


def decode_batch(model, tokenizer, config, ids, mask, strategy=None):
    cfg = config['inference']
    strategy = strategy or cfg['decode_strategy']
    args = (model, ids, mask, tokenizer.bos_idx, tokenizer.eos_idx,
            tokenizer.pad_idx, cfg['max_decode_length'])
    if strategy == 'greedy':
        return greedy_decode(*args)
    if strategy == 'beam':
        return beam_search_decode(*args, beam_size=cfg['beam_size'],
                                  length_penalty=cfg['length_penalty'])
    raise ValueError(f'Unknown decode strategy: {strategy}')


def decode_text(tokenizer, ids):
    return tokenizer.decode(ids, remove_special=True, join_bpe=True).strip()


class Translator:
    def __init__(self, model, tokenizer, config, device):
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer
        from subword_nmt.apply_bpe import BPE

        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        data = config['data']
        self.normalizer = MosesPunctNormalizer(lang=data['src_lang'])
        self.moses = MosesTokenizer(lang=data['src_lang'])
        self.detokenizer = MosesDetokenizer(lang=data['tgt_lang'])
        with open(config['paths']['bpe_codes_file'], encoding='utf-8') as codes:
            self.bpe = BPE(codes)

    @torch.inference_mode()
    def translate(self, text, decode_strategy=None, return_details=False):
        normalized = self.normalizer.normalize(text.strip())
        tokenized = self.moses.tokenize(normalized, return_str=True).lower()
        source = self.bpe.process_line(tokenized).split()
        if not source:
            raise ValueError('Source text is empty')
        ids, mask = encode_sources(self.tokenizer, [source], self.config, self.device)
        generated, output = decode_batch(self.model, self.tokenizer, self.config,
                                         ids, mask, decode_strategy)
        target_ids = generated[0].tolist()
        tokenized_target = decode_text(self.tokenizer, target_ids)
        translation = self.detokenizer.detokenize(tokenized_target.split())
        if not return_details:
            return translation

        def average_heads(attention):
            attention = attention[0].detach().float().cpu()
            return attention.mean(dim=0) if attention.ndim == 3 else attention

        source_ids = ids[0][mask[0].eq(0)].tolist()
        details = {
            'src_tokens': [self.tokenizer.id_to_token[i] for i in source_ids],
            'tgt_tokens': [self.tokenizer.id_to_token[i] for i in target_ids],
            'self_attn': average_heads(output.all_self_attentions[-1]),
            'cross_attn': average_heads(output.all_cross_attentions[-1]),
        }
        return translation, details

    def save_attention_heatmap(self, save_path, src_tokens, tgt_tokens,
                               self_attn, cross_attn):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = [self.tokenizer.id_to_token[self.tokenizer.bos_idx]] + tgt_tokens[:-1]
        width = max(12, (len(src_tokens) + len(prefix)) * 0.34)
        height = max(5, len(tgt_tokens) * 0.32)
        fig, axes = plt.subplots(1, 2, figsize=(width, height), constrained_layout=True)
        try:
            for ax, matrix, labels, title in [
                (axes[0], self_attn, prefix, 'Decoder self-attention'),
                (axes[1], cross_attn, src_tokens, 'Decoder cross-attention'),
            ]:
                values = torch.as_tensor(matrix).detach().float().cpu()
                while values.ndim > 2:
                    values = values.mean(dim=0)
                values = values[:len(tgt_tokens), :len(labels)]
                image = ax.imshow(values.numpy(), cmap='viridis', aspect='auto',
                                  interpolation='nearest', vmin=0)
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
                ax.set_yticks(range(len(tgt_tokens)), tgt_tokens, fontsize=8)
                ax.set_title(title)
                ax.set_ylabel('Generated token')
                fig.colorbar(image, ax=ax, shrink=0.8)
            fig.savefig(path, format='png', dpi=160, bbox_inches='tight')
        finally:
            plt.close(fig)
        return path
