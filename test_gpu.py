import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.rand(1000, 1000, device="cuda")
    y = x @ x

    print("GPU computation successful!")
    print("Output shape:", y.shape)
