"""
Tokenizer
Token IDs
Embeddings
Positional Encodings
Encoder

Transformer

Decoder
reverse
"""

import torch
import torch.nn as nn


class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, d_model):
        super(EmbeddingLayer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = d_model ** 0.5

    def forward(self, x):
        return self.embedding(x) * self.scale


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(p=0.1)

        position = torch.arange(max_len).unsqueeze(1)
        dimension = torch.arange(0, d_model, 2)
        div_term = torch.exp(
            dimension * (-torch.log(torch.tensor(10000.0)) / d_model)
            )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])

if __name__ == "__main__":
    embedding = EmbeddingLayer(1000, 128)
    pos_encoding = PositionalEncoding(128, max_len=5000)

    x = torch.tensor([[1, 5, 20, 42],
                    [3, 8, 10, 15]])

    output = embedding(x)
    output = pos_encoding(output)

    print(output.shape)
    print(dict(pos_encoding.named_parameters()).keys())
    print(dict(pos_encoding.named_buffers()).keys())