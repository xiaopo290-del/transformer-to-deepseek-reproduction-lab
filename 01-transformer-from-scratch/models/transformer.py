import torch
from torch import nn
from torch.nn import functional as F

from .components import (DecoderOutput, EncoderOutput, MultiHeadAttention, PositionwiseFFN,
                         TransformerBlockOutput, TransformerEmbedding, TransformerOutput,
                         create_decoder_self_mask, create_padding_mask)


def layer_norm(cfg):
    return nn.LayerNorm(cfg["d_model"], eps=cfg["layer_norm_eps"])


class TransformerBlock(nn.Module):
    def __init__(self, cfg_model, add_cross_attention=False):
        super().__init__()
        self.norm_first = cfg_model["norm_first"]
        self.self_attn = MultiHeadAttention(cfg_model)
        self.self_norm = layer_norm(cfg_model)
        self.cross_attn = MultiHeadAttention(cfg_model) if add_cross_attention else None
        if add_cross_attention:
            self.cross_norm = layer_norm(cfg_model)
        self.ffn = PositionwiseFFN(cfg_model)
        self.ffn_norm = layer_norm(cfg_model)
        self.dropout = nn.Dropout(cfg_model["dropout"])

    def _residual(self, x, update, norm):
        x = x + self.dropout(update)
        return x if self.norm_first else norm(x)

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        q = self.self_norm(x) if self.norm_first else x
        attention = self.self_attn(q, q, q, self_mask)
        x = self._residual(x, attention.hidden_states, self.self_norm)
        cross_weights = None
        if self.cross_attn is not None:
            q = self.cross_norm(x) if self.norm_first else x
            cross = self.cross_attn(q, memory, memory, memory_mask)
            x = self._residual(x, cross.hidden_states, self.cross_norm)
            cross_weights = cross.attention_weights
        update = self.ffn(self.ffn_norm(x) if self.norm_first else x)
        x = self._residual(x, update, self.ffn_norm)
        return TransformerBlockOutput(x, attention.attention_weights, cross_weights)


class TransformerEncoder(nn.Module):
    def __init__(self, cfg, pad_idx):
        super().__init__()
        self.embedding = TransformerEmbedding(cfg, pad_idx)
        self.layers = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg["num_encoder_layers"]))
        self.final_norm = layer_norm(cfg) if cfg["norm_first"] else nn.Identity()

    def forward(self, inputs, padding_mask):
        x = self.embedding(inputs)
        attns = []
        for layer in self.layers:
            out = layer(x, padding_mask)
            x = out.hidden_states
            attns.append(out.self_attn_weights)
        return EncoderOutput(self.final_norm(x), padding_mask, attns)


class TransformerDecoder(nn.Module):
    def __init__(self, cfg, pad_idx, shared_words=None):
        super().__init__()
        self.embedding = TransformerEmbedding(cfg, pad_idx, shared_words)
        self.layers = nn.ModuleList(TransformerBlock(cfg, True) for _ in range(cfg["num_decoder_layers"]))
        self.final_norm = layer_norm(cfg) if cfg["norm_first"] else nn.Identity()
        self.output_projection = None if cfg["share_embedding"] else nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)

    def forward(self, inputs, self_mask, memory, memory_mask):
        x = self.embedding(inputs)
        self_attns, cross_attns = [], []
        for layer in self.layers:
            out = layer(x, self_mask, memory, memory_mask)
            x = out.hidden_states
            self_attns.append(out.self_attn_weights)
            cross_attns.append(out.cross_attn_weights)
        x = self.final_norm(x)
        logits = (F.linear(x, self.embedding.word_embeddings.weight) if self.output_projection is None
                  else self.output_projection(x))
        return DecoderOutput(x, logits, self_attns, cross_attns)


class TransformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = config["model"]
        if cfg["vocab_size"] is None:
            raise ValueError("Build dataloaders or set model.vocab_size first")
        self.pad_idx = config["data"]["special_tokens"]["pad_idx"]
        self.share_embedding = cfg["share_embedding"]
        self.init_method = cfg["init_method"]
        self.encoder = TransformerEncoder(cfg, self.pad_idx)
        words = self.encoder.embedding.word_embeddings if self.share_embedding else None
        self.decoder = TransformerDecoder(cfg, self.pad_idx, words)
        self._init_weights()
        if self.share_embedding:
            words.weight.register_hook(self._freeze_pad_gradient)

    def _freeze_pad_gradient(self, grad):
        result = grad.clone()
        result[self.pad_idx].zero_()
        return result

    @torch.no_grad()
    def _init_weights(self):
        if self.init_method != "pytorch_default":
            initialize = {"xavier_uniform": nn.init.xavier_uniform_, "xavier_normal": nn.init.xavier_normal_}[self.init_method]
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim > 1:
                    initialize(param)
                elif name.endswith("bias"):
                    param.zero_()
                else:
                    param.fill_(1.0)
        for stack in (self.encoder, self.decoder):
            stack.embedding.word_embeddings.weight[self.pad_idx].zero_()

    @staticmethod
    def _expand_mask(mask):
        return mask[:, None, None, :].float() if mask.ndim == 2 else mask.float()

    def encode(self, encoder_inputs, encoder_inputs_mask=None):
        mask = (create_padding_mask(encoder_inputs, self.pad_idx) if encoder_inputs_mask is None
                else self._expand_mask(encoder_inputs_mask))
        return self.encoder(encoder_inputs, mask)

    def decode(self, decoder_inputs, encoder_outputs, encoder_inputs_mask=None):
        mask = encoder_outputs.padding_mask if encoder_inputs_mask is None else self._expand_mask(encoder_inputs_mask)
        self_mask = create_decoder_self_mask(decoder_inputs, self.pad_idx)
        return self.decoder(decoder_inputs, self_mask, encoder_outputs.last_hidden_state, mask)

    def forward(self, encoder_inputs, decoder_inputs, encoder_inputs_mask=None):
        encoded = self.encode(encoder_inputs, encoder_inputs_mask)
        decoded = self.decode(decoder_inputs, encoded)
        return TransformerOutput(decoded.logits, encoded, decoded)
