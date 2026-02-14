import torch
import torch.nn as nn
from utils.dataloader import get_visda_loaders
from models.backbone import ResNet50Generator
from models.modules import Classifier

def calculate_accuracy(model_path, data_root):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    _, val_loader, _ = get_visda_loaders(data_root, batch_size=32)
    
    # 2. Reconstruct Model
    generator = ResNet50Generator().to(device)
    classifier = Classifier().to(device)
    
    # Load trained weights
    checkpoint = torch.load(model_path)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    generator.eval()
    classifier.eval()
    
    correct = 0
    total = 0
    
    print(f"Starting Validation on {device}...")
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            # Forward Pass
            features = generator(images)
            outputs = classifier(features)
            
            # Calculate Top-1
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    print(f"Final Validation Top-1 Accuracy: {accuracy:.2f}%")
    return accuracy

if __name__ == "__main__":
    # Ensure you saved your model as 'ganda_model.pth' in main.py
    calculate_accuracy('ganda_model.pth', './data')