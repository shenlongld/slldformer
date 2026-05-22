import math
import torch
import torch.nn as nn

class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        assert(self.d_model % n_heads == 0), f"self.d_model % n_heads != 0"
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model, bias = False)
        self.W_k = nn.Linear(d_model, d_model, bias = False)
        self.W_v = nn.Linear(d_model, d_model, bias = False)
        self.W_o = nn.Linear(d_model, d_model, bias = True)

        self.dropout = nn.Dropout(dropout)
    
    def QKVattention(self, Q, K, V, mask = None):
        # Q, K, V: (batch_size, n_heads, seq_len, d_k)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores, dim = -1)
        weights = self.dropout(weights)
        output = torch.matmul(weights, V)
        # (batch_size, n_heads, seq_len, d_k)
        return output
    
    def forward(self, Q, K, V, mask = None):
        # Q, K, V: (batch_size, seq_len, d_model)

        # (batch_size, seq_len, d_model) ---> (batch, seq_len, n_heads, d_k)
        batch_size = Q.size(0)
        Q = self.W_q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        result = self.QKVattention(Q, K, V, mask)
        # (batch_size, n_heads, seq_len, d_k)
        result = result.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        result = self.W_o(result)  
        
        #(batch_size, seq_len, d_model)
        return result


