import torch
import torch.nn as nn
from utils.dataloader import get_visda_loaders
from models.backbone import ResNet50Generator
from models.modules import Discriminator, Classifier
from core.da_logic import DALogic
from core.losses import global_statistic_alignment_loss, compute_adv_loss
from tqdm import tqdm

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
loader_src, loader_val, loader_tgt = get_visda_loaders('./data', batch_size=16)

# Models
generator = ResNet50Generator().to(device)
classifier = Classifier().to(device)
discriminator = Discriminator().to(device)
logic = DALogic()

# Optimizers
optimizer_g = torch.optim.SGD(
    list(generator.parameters()) + list(classifier.parameters()),
    lr=0.01,
    momentum=0.9
)

optimizer_d = torch.optim.Adam(
    discriminator.parameters(),
    lr=0.0001
)

ce_criterion = nn.CrossEntropyLoss()

# def train_epoch(epoch):
#     generator.train()
#     classifier.train()
#     discriminator.train()

#     anchors = logic.generate_pfr_anchors(epoch)

#     for (src_img, src_label), (tgt_img, _) in zip(loader_src, loader_tgt):

#         src_img = src_img.to(device)
#         src_label = src_label.to(device)
#         tgt_img = tgt_img.to(device)

#         # ==========================================================
#         # 1️⃣ Generator + Classifier Update
#         # ==========================================================
#         src_feat = generator(src_img)
#         tgt_feat = generator(tgt_img)

#         src_logits = classifier(src_feat)
#         tgt_logits = classifier(tgt_feat)

#         src_pred = torch.softmax(src_logits, dim=1)
#         tgt_pred = torch.softmax(tgt_logits, dim=1)

#         # Source Classification Loss
#         ce_loss = ce_criterion(src_logits, src_label)

#         # Statistic Alignment Loss
#         tgt_pseudo = torch.argmax(tgt_pred, dim=1)

#         stat_loss = (
#             global_statistic_alignment_loss(src_feat, src_label, anchors, 12) +
#             global_statistic_alignment_loss(tgt_feat, tgt_pseudo, anchors, 12)
#         )

#         # Adversarial Loss (for Generator)
#         src_adv = compute_adv_loss(discriminator, src_feat, src_pred)
#         tgt_adv = compute_adv_loss(discriminator, tgt_feat, tgt_pred)

#         adv_loss = -torch.mean(
#             torch.log(src_adv + 1e-8) +
#             torch.log(1 - tgt_adv + 1e-8)
#         )

#         total_g_loss = ce_loss + stat_loss + adv_loss

#         optimizer_g.zero_grad()
#         total_g_loss.backward()
#         optimizer_g.step()

#         # ==========================================================
#         # 2️⃣ Discriminator Update (Recompute Forward!)
#         # ==========================================================
#         optimizer_d.zero_grad()

#         # Detach features so generator is NOT updated
#         src_feat_det = src_feat.detach()
#         tgt_feat_det = tgt_feat.detach()

#         src_pred_det = src_pred.detach()
#         tgt_pred_det = tgt_pred.detach()

#         src_adv_d = compute_adv_loss(discriminator, src_feat_det, src_pred_det)
#         tgt_adv_d = compute_adv_loss(discriminator, tgt_feat_det, tgt_pred_det)

#         d_loss = -torch.mean(
#             torch.log(src_adv_d + 1e-8) +
#             torch.log(1 - tgt_adv_d + 1e-8)
#         )

#         d_loss.backward()
#         optimizer_d.step()

#     print(
#         f"Epoch {epoch} | "
#         f"G Loss: {total_g_loss.item():.4f} | "
#         f"D Loss: {d_loss.item():.4f}"
#     )

def train_epoch(epoch):
    generator.train()
    classifier.train()
    anchors = logic.generate_pfr_anchors(epoch)
    
    # Wrap the source loader with tqdm for a progress bar
    # We use zip(loader_src, loader_tgt), so we wrap loader_src to track progress
    tepoch = tqdm(zip(loader_src, loader_tgt), unit="batch", total=len(loader_src))
    tepoch.set_description(f"Epoch {epoch}")

    for (src_img, src_label), (tgt_img, _) in tepoch:
        src_img, src_label, tgt_img = src_img.to(device), src_label.to(device), tgt_img.to(device)
        
        # 1. Forward Pass
        src_feat = generator(src_img)
        tgt_feat = generator(tgt_img)
        src_pred = torch.softmax(classifier(src_feat), dim=1)
        tgt_pred = torch.softmax(classifier(tgt_feat), dim=1)
        
        # 2. Losses
        ce_loss = nn.CrossEntropyLoss()(classifier(src_feat), src_label)
        
        tgt_pseudo = torch.argmax(tgt_pred, dim=1)
        stat_loss = global_statistic_alignment_loss(src_feat, src_label, anchors, 12) + \
                    global_statistic_alignment_loss(tgt_feat, tgt_pseudo, anchors, 12)
        
        src_adv = compute_adv_loss(discriminator, src_feat, src_pred)
        tgt_adv = compute_adv_loss(discriminator, tgt_feat, tgt_pred)
        adv_loss = -torch.mean(torch.log(src_adv + 1e-8) + torch.log(1 - tgt_adv + 1e-8))

        # 3. Update Generator & Classifier
        total_g_loss = ce_loss + stat_loss + adv_loss
        optimizer_g.zero_grad()
        total_g_loss.backward(retain_graph=True)
        optimizer_g.step()
        
        # 4. Update Discriminator
        optimizer_d.zero_grad()
        # RE-RUN compute_adv_loss without detaching the discriminator's path
        # But we detach features/preds so we don't accidentally update the Generator here
        d_src_adv = compute_adv_loss(discriminator, src_feat.detach(), src_pred.detach())
        d_tgt_adv = compute_adv_loss(discriminator, tgt_feat.detach(), tgt_pred.detach())
        # Calculate loss: Discriminator wants to output 1 for Source, 0 for Target
        # Use Binary Cross Entropy or the log-sum formula from the paper
        d_loss = -torch.mean(torch.log(d_src_adv + 1e-8) + torch.log(1 - d_tgt_adv + 1e-8))
        d_loss.backward() # This will now work because d_src_adv has a grad_fn
        optimizer_d.step()
        # Update the progress bar with the current loss values
        tepoch.set_postfix(ce_loss=ce_loss.item(), stat_loss=stat_loss.item(), adv_loss=adv_loss.item())


# ==============================================================
# Training Loop
# ==============================================================

for epoch in range(10):
    train_epoch(epoch)
    print(f"Epoch {epoch} Complete")