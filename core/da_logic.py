import torch

class DALogic:
    def __init__(self, num_classes=12, feature_dim=2048):
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        # m = floor(D / (C + 1)) to define unique orthogonal traits [cite: 338]
        self.m = feature_dim // (num_classes + 1)
        self.alpha = 1.0 / (num_classes + 1) # Scaling factor for dynamic weighting [cite: 359]

    def generate_pfr_anchors(self, epoch):
        """
        Generates anchors using OFR (differences) and CFR (similarities)[cite: 336, 346].
        """
        # Scale to emphasize discriminative traits and reduce similarities over time [cite: 360]
        ofr_weight = 1.0 / (self.alpha ** min(epoch, 3)) 
        cfr_weight = self.alpha ** min(epoch, 3)
        
        anchors = []
        for c in range(self.num_classes):
            # OFR: Vectorized Orthogonal Feature Representation [cite: 336]
            ofr = torch.zeros(self.num_classes * self.m)
            ofr[c * self.m : (c + 1) * self.m] = 1.0
            
            # CFR: Vectorized Common Feature Representation [cite: 346]
            cfr_dim = self.feature_dim - (self.num_classes * self.m)
            cfr = torch.ones(cfr_dim)
            
            # Concatenate to form the PFR term [cite: 352]
            anchor = torch.cat([ofr * ofr_weight, cfr * cfr_weight])
            anchors.append(anchor)
            
        return torch.stack(anchors).cuda()