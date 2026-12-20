import torch
import torchvision
import platform
import psutil

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CPU:", platform.processor())

print(
    "RAM:",
    round(psutil.virtual_memory().total / 1024**3, 2),
    "GB"
)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA Version:", torch.version.cuda)

    vram = torch.cuda.get_device_properties(0).total_memory
    print("VRAM:", round(vram / 1024**3, 2), "GB")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

x = torch.rand(1000, 1000).to(device)
y = torch.rand(1000, 1000).to(device)

z = x @ y

print("Tensor device:", z.device)
print("Setup successful!")