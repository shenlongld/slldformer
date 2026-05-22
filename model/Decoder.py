import torch.nn as nn
from . import Attention
from . import FeedForward

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout = 0.1):
        super().__init__()
        self.self_attn = Attention.MultiheadAttention(d_model, n_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = Attention.MultiheadAttention(d_model, n_heads, dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = FeedForward.FeedForward(d_model, d_ff, dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, src, tgt_mask = None, src_mask = None):
        # tgt: (batch_size, tgt_seq_len, d_model)
        # src: (batch_size, src_seq_len, d_model) Encoder-KV
        # tgt_mask: (batch_size, 1, 1, tgt_seq_len)
        # src_mask: (batch_size, 1, 1, src_seq_len)

        # 询问做一次 self-attention
        x = tgt
        prex = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, tgt_mask)
        x = self.dropout1(x)
        x = prex + x

        # 对 memory 做一次 cross-attention
        prex = x
        x = self.norm2(x)
        x = self.cross_attn(x, src, src, src_mask)
        x = self.dropout2(x)
        x = prex + x

        # feedforward
        prex = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = self.dropout3(x)
        x = prex + x
        return x
    
class Decoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, num_layers, dropout = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])
    
    def forward(self, x, src, tgt_mask = None, src_mask = None):
        for layer in self.layers:
            x = layer(x, src, tgt_mask, src_mask)
        return x
