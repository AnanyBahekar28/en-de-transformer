'''
ffn = PositionWiseFeedForward(d_model=32, d_ff=128)
x = torch.randn(2, 5, 32)
output = ffn(x)

print("Output:", output.shape)  # torch.Size([2, 5, 32])
'''

'''
model = EncoderLayer(d_model=32, num_heads=4, d_ff=128)
x = torch.randn(2, 6, 32)  # [batch_size, seq_length, d_model]

print("Input shape:", x.shape)
output = model(x)
print("Output shape:", output.shape)
'''

'''
x = torch.randn(2, 6, 32)  # [batch_size, seq_length, d_model]
model = Encoder(num_layers=2, d_model=32, num_heads=4, d_ff=128)
output = model(x)

print("Output shape:", output.shape)  # torch.Size([2, 6, 32])
'''


import torch
import torch.nn as nn
from models.attention import MultiHeadAttention

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.multi_head_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        # Multi-head attention
        attn_output, _ = self.multi_head_attention(x, x, x, mask)
        x = self.layer_norm1(x + attn_output)

        # Feed-forward network
        ff_output = self.feed_forward(x)
        x = self.layer_norm2(x + self.dropout(ff_output))

        return x

class Encoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        x = self.layer_norm(x)
        return x

