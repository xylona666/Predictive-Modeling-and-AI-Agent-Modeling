"""Utilities for human conversation semantic analysis."""
import sys
import torch

print("Python path:", sys.executable)
print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())