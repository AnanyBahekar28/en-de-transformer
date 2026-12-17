'''
Q = torch.randn(2, 4, 32)
K = torch.randn(2, 4, 32)
V = torch.randn(2, 4, 32)

output, weights = scaled_dot_product_attention(Q, K, V)

print("Output:", output.shape)
print("Weights:", weights.shape)
print("Row sums:", weights.sum(dim=-1))
'''


import torch
import torch.nn.functional as F
import math


def scaled_dot_product_attention(Q, K, V, mask=None):

    attn_scores = torch.matmul(Q, K.transpose(-2, -1))
    attn_scores = attn_scores / math.sqrt(Q.size(-1))

    if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

    attention_weights = F.softmax(attn_scores, dim=-1)

    output = torch.matmul(attention_weights, V)

    return output, attention_weights

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = torch.nn.Linear(d_model, d_model)
        self.W_k = torch.nn.Linear(d_model, d_model)
        self.W_v = torch.nn.Linear(d_model, d_model)
        self.W_o = torch.nn.Linear(d_model, d_model)
        self.dropout = torch.nn.Dropout(p=0.1)

    def forward(self, query, key, value, mask=None):
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        batch_size = query.size(0)

        Q = Q.reshape(Q.size(0), Q.size(1), self.num_heads, self.d_k).transpose(1, 2)
        K = K.reshape(K.size(0), K.size(1), self.num_heads, self.d_k).transpose(1, 2)
        V = V.reshape(V.size(0), V.size(1), self.num_heads, self.d_k).transpose(1, 2)

        attn_output, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        output = self.W_o(attn_output)
        output = self.dropout(output)

        return output, attention_weights



if __name__ == "__main__":
    d_model = 32
    num_heads = 4

    attention = MultiHeadAttention(d_model, num_heads)

    query = torch.randn(2, 5, d_model)  # [batch, query_length, d_model]
    key = torch.randn(2, 7, d_model)    # [batch, key_length, d_model]
    value = torch.randn(2, 7, d_model)

    mask = torch.ones(2, 1, 1, 7)
    mask[..., -1] = 0  # Hide the final key

    output, weights = attention(query, key, value, mask)

    print("Output:", output.shape)
    print("Weights:", weights.shape)
    print("Row sums:", weights.sum(dim=-1))
    print("Masked key weights:", weights[..., -1])