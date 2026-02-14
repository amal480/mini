import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self, input_dim=24576): # 2048 * 12
        super(Discriminator, self).__init__()
        # Optimized structure: FC-ReLU-DROP-FC-ReLU-DROP-FC-Sigmoid [cite: 415]
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

class Classifier(nn.Module):
    def __init__(self, feature_dim=2048, num_classes=12):
        super(Classifier, self).__init__()
        # Standard softmax predictor [cite: 415]
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.fc(x)