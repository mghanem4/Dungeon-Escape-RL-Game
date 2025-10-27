import torch, platform
print("OS:", platform.system())
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())