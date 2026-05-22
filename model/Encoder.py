import torch.nn as nn
from . import Attention
from . import FeedForward

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout = 0.1):
        super().__init__()
        self.self_attn = Attention.MultiheadAttention(d_model, n_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = FeedForward.FeedForward(d_model, d_ff, dropout)

        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x, mask = None):
        prex = x
        x = self.norm1(x) # 先归一化再残差
        x = self.self_attn(x, x, x, mask)
        x = self.dropout1(x)
        x = prex + x

        prex = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout2(x)
        x = prex + x

        return x

class Encoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, num_layers, dropout = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range (num_layers)])
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x, mask = None):
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        return x