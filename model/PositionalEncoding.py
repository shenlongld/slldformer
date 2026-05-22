import torch.nn as nn
import torch
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len = 5000):
        super().__init__()
        """ 
            位置编码
            den = 10000 ^ (2i / dmodel) // for 2i + 1 turns to 2i
            PE = sin(pos * 1 / den) for 2i and cos for 2i + 1
        """
        position = torch.arange(0, max_len, dtype = torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -math.log(10000) / d_model)
        
        pe = torch.zeros(1, max_len, d_model) #(1, max_len, d_model)
        pe[0, ::, 0::2] = torch.sin(position * div_term) # (max_len, 1) * d_model
        pe[0, ::, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x