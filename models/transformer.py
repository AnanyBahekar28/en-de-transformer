import torch
import torch.nn as nn
from models.encoder import Encoder
from models.decoder import Decoder
from models.embeddings import EmbeddingLayer, PositionalEncoding

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, num_layers, d_ff, max_len=5000, dropout=0.1):
        super().__init__()

        self.src_embedding = EmbeddingLayer(src_vocab_size, d_model)
        self.tgt_embedding = EmbeddingLayer(tgt_vocab_size, d_model)

        self.src_positional_encoding = PositionalEncoding(d_model, max_len)
        self.tgt_positional_encoding = PositionalEncoding(d_model, max_len)

        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)

        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src_tokens, tgt_tokens, src_mask=None, tgt_mask=None):
        src_embeddings = self.src_embedding(src_tokens)
        src_embeddings = self.src_positional_encoding(src_embeddings)

        tgt_embeddings = self.tgt_embedding(tgt_tokens)
        tgt_embeddings = self.tgt_positional_encoding(tgt_embeddings)

        encoder_output = self.encoder(src_embeddings, src_mask)
        decoder_output = self.decoder(tgt_embeddings, encoder_output, tgt_mask, src_mask)

        output_logits = self.output_projection(decoder_output)

        return output_logits

if __name__ == "__main__":
    model = Transformer(
        src_vocab_size=100,
        tgt_vocab_size=120,
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
    )

    src_tokens = torch.randint(0, 100, (2, 7))
    tgt_tokens = torch.randint(0, 120, (2, 5))

    tgt_mask = torch.tril(
        torch.ones(5, 5, dtype=torch.bool)
    )[None, None, :, :]

    logits = model(src_tokens, tgt_tokens, tgt_mask=tgt_mask)

    print("Logits:", logits.shape)  # torch.Size([2, 5, 120])