import torch
import torch.nn as nn

class network(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)

x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)

model = network()


output = model(x)


print("Output:", output)
print("Model parameters:", list(model.parameters()))
print("Gradients:", output.backward(x))