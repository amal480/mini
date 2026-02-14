import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNet50Generator(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNet50Generator, self).__init__()
        # Load the base ResNet-50 model [cite: 414]
        # Weights are used for initial feature extraction capabilities [cite: 157]
        resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Remove the final fully connected layer (fc)
        # We need the 2048-dimensional embedding, not the 1000-class prediction
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # The output dimension for ResNet-50 before the FC layer is 2048 
        self.output_dim = 2048

    def forward(self, x):
        # Extract features [cite: 152]
        x = self.features(x)
        # Flatten the output from (Batch, 2048, 1, 1) to (Batch, 2048)
        x = torch.flatten(x, 1)
        return x