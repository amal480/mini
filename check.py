import torch
import torchvision
import os
import sys
from PIL import Image

def check_environment():
    print("=== GAN-DA Project Environment Check ===")
    
    # 1. Hardware Check
    print(f"\n[1/4] Hardware & PyTorch:")
    gpu_available = torch.cuda.is_available()
    device = "CUDA (GPU)" if gpu_available else "CPU"
    print(f"  - Device Detected: {device}")
    if gpu_available:
        print(f"  - GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"  - CUDA Version: {torch.version.cuda}")
    else:
        print("  - ! Warning: ResNet-50 training on CPU will be extremely slow.")
    
    # 2. Dependency Check
    print(f"\n[2/4] Software Dependencies:")
    try:
        import numpy
        import PIL
        print(f"  - PyTorch: {torch.__version__}")
        print(f"  - Torchvision: {torchvision.__version__}")
        print(f"  - NumPy: {numpy.__version__}")
        print(f"  - PIL/Pillow: {PIL.__version__}")
    except ImportError as e:
        print(f"  - ! Missing Dependency: {e}")

    # 3. Data Structure Check
    print(f"\n[3/4] Data Structure (VisDA-2017):")
    data_paths = {
        "Train (Source)": "data/train",
        "Validation": "data/validation",
        "Test (Target)": "data/test"
    }
    
    for name, path in data_paths.items():
        if os.path.exists(path):
            subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
            list_exists = os.path.exists(os.path.join(path, "image_list.txt"))
            print(f"  - {name}: FOUND ({len(subdirs)} subfolders, image_list.txt: {'Yes' if list_exists else 'No'})")
        else:
            print(f"  - ! {name}: NOT FOUND at {path}")

    # 4. GAN-DA Parameter Verification
    print(f"\n[4/4] GAN-DA Metadata Logic:")
    feature_dim = 2048 # ResNet-50 output [cite: 414]
    num_classes = 12   # VisDA categories [cite: 410, 541]
    m = feature_dim // (num_classes + 1)
    print(f"  - Target Feature Dimension: {feature_dim}")
    print(f"  - Calculated 'm' (OFR dimension): {m}")
    print(f"  - Required Discriminator Input: {feature_dim * num_classes} (for multilinear conditioning)")

if __name__ == "__main__":
    check_environment()