import torch
import transformers
import pandas as pd

print("=" * 40)
print(f"PyTorch Version: {torch.__version__}")
print(f"Transformers Version: {transformers.__version__}")
print(f"Pandas Version: {pd.__version__}")

# Check for Apple Silicon GPU acceleration
if torch.backends.mps.is_available():
    print("Device: Apple Silicon GPU (MPS) is available and ready!")
else:
    print("Device: Running on CPU.")
print("=" * 40)