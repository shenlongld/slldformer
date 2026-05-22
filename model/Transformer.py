import torch.nn as nn
import math
from . import Decoder
from . import Encoder
from .PositionalEncoding import PositionalEncoding

class Transformer(nn.Module):
    def __init__(self, src_vsize, tgt_vsize, d_model, n_heads, d_ff, num_layers, dropout = 0.1):
        super().__init__()
        self.encoder_embedding = nn.Embedding(src_vsize, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vsize, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        self.dropout = nn.Dropout(dropout)
        self.encoder = Encoder.Encoder(d_model, n_heads, d_ff, num_layers, dropout)
        self.decoder = Decoder.Decoder(d_model, n_heads, d_ff, num_layers, dropout)
        # 概率表
        self.fc_out = nn.Linear(d_model, tgt_vsize)

    def forward(self, src, tgt, src_mask = None, tgt_mask = None):
        # src: (batch_size, src_seq_len)
        # tgt: (batch_size, tgt_seq_len)
        src = self.encoder_embedding(src) * math.sqrt(self.encoder_embedding.embedding_dim)
        tgt = self.decoder_embedding(tgt) * math.sqrt(self.decoder_embedding.embedding_dim)

        src = self.positional_encoding(src)
        tgt = self.positional_encoding(tgt)

        src = self.dropout(src)
        tgt = self.dropout(tgt)

        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, tgt_mask, src_mask)

        res = self.fc_out(dec_output)
        return res

