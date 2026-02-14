import torch
import torch.nn as nn

def run_smoke_test():
    print("=== GAN-DA Smoke Test ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")
    
    if device.type == 'cpu':
        print("FAILED: GPU not detected. Check CUDA installation.")
        return

    # Simulate ResNet-50 features (f) and 12-class predictions (y)
    batch_size = 4
    feature_dim = 2048
    num_classes = 12
    
    f = torch.randn(batch_size, feature_dim).to(device)
    y = torch.randn(batch_size, num_classes).to(device)
    
    print(f"Testing Multilinear Conditioning (f ⊗ y)...")
    try:
        # The core GAN-DA conditioning step
        op = torch.bmm(y.unsqueeze(2), f.unsqueeze(1))
        conditioning = op.view(-1, num_classes * feature_dim)
        
        print(f"  - Output Shape: {list(conditioning.shape)}")
        print(f"  - Target Size: {num_classes * feature_dim}")
        
        if conditioning.shape[1] == 24576:
            print("SUCCESS: Multilinear conditioning dimensions are correct.")
        else:
            print("FAILED: Dimension mismatch.")
            
    except Exception as e:
        print(f"CRASH: {e}")

if __name__ == "__main__":
    run_smoke_test()