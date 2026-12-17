import torch
import torch.nn as nn
from models.attention import MultiHeadAttention
from models.encoder import PositionWiseFeedForward

def create_padding_mask(seq, pad_idx, device='cpu'):
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2).to(device)

def create_causal_mask(target_length, device='cpu'):
    mask = torch.tril(
        torch.ones(target_length, target_length, device=device, dtype=torch.bool)
    )
    return mask.unsqueeze(0).unsqueeze(0)
'''
mask = create_causal_mask(4, device='cpu')
print(mask[0, 0].int())
'''

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.layer_norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, encoder_output, tgt_mask=None, src_mask=None):
        # Masked Self-attention
        self_attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.layer_norm1(x + self_attn_output)

        # Cross-attention
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.layer_norm2(x + cross_attn_output)

        # Feed-forward network
        ff_output = self.feed_forward(x)
        x = self.layer_norm3(x + self.dropout(ff_output))

        return x

class Decoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask, src_mask)
        x = self.layer_norm(x)
        return x




''' Decoder Test
if __name__ == "__main__":
    d_model = 32
    decoder = Decoder(num_layers=2, d_model=d_model, num_heads=4, d_ff=128)

    input_seq = torch.randn(2, 5, d_model)
    encoder_output = torch.randn(2, 7, d_model)
    tgt_mask = create_causal_mask(target_length=5)
    src_tokens = torch.tensor([
        [1, 2, 3, 4, 5, 0, 0],
        [4, 5, 6, 7, 0, 0, 0],
    ])
    src_mask = create_padding_mask(src_tokens, pad_idx=0)

    decoder.eval()
    with torch.no_grad():
        output = decoder(input_seq, encoder_output, tgt_mask, src_mask)

    print("Decoder output shape:", output.shape)
    assert len(decoder.layers) == 2
    assert output.shape == (2, 5, d_model)
'''


''' Decoder Layer Test
if __name__ == "__main__":
    d_model = 32
    decoder_layer = DecoderLayer(d_model=d_model, num_heads=4, d_ff=128)

    x = torch.randn(2, 5, d_model)
    encoder_output = torch.randn(2, 7, d_model)

    tgt_mask = create_causal_mask(target_length=5)
    src_tokens = torch.tensor([
        [1, 2, 3, 4, 5, 0, 0],
        [4, 5, 6, 7, 0, 0, 0],
    ])
    src_mask = create_padding_mask(src_tokens, pad_idx=0)

    decoder_layer.eval()
    with torch.no_grad():
        output = decoder_layer(x, encoder_output, tgt_mask, src_mask)

    print("tgt_mask:", tgt_mask.shape)
    print("src_mask:", src_mask.shape)
    print("output:", output.shape)

    assert tgt_mask.shape == (1, 1, 5, 5)
    assert src_mask.shape == (2, 1, 1, 7)
    assert output.shape == (2, 5, d_model)
'''