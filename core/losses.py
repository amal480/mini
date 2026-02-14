import torch
import torch.nn as nn

def global_statistic_alignment_loss(features, labels, anchors, num_classes):
    """
    Minimizes Term.2 of Eq.(1) by aligning batch features with global PFR anchors[cite: 54, 293].
    """
    loss = 0
    count = 0
    for c in range(num_classes):
        mask = (labels == c)
        if mask.any():
            # Align sampled batch to the global statistical awareness term [cite: 292, 314]
            diff = features[mask] - anchors[c]
            loss += torch.mean(torch.norm(diff, p=2))
            count += 1
    return loss / count if count > 0 else torch.tensor(0.0).cuda()

def compute_adv_loss(discriminator, features, softmax_outputs):
    """
    Implements Multilinear Conditioning (f ⊗ y) for joint distribution modeling[cite: 368, 374].
    This results in the 24,576-dimension input you verified[cite: 338, 365].
    """
    batch_size = features.size(0)
    # Joint distribution modeling of features and inferred labels [cite: 377]
    op = torch.bmm(softmax_outputs.unsqueeze(2), features.unsqueeze(1))
    conditioning = op.view(batch_size, -1) 
    return discriminator(conditioning)