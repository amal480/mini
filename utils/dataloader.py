import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class VisDADataset(Dataset):
    def __init__(self, root_dir, list_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        with open(os.path.join(root_dir, list_file), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 1:
                    img_path = parts[0]
                    # Source labels are 0-11; Target (test) may use -1 if unlabeled
                    label = int(parts[1]) if len(parts) > 1 else -1
                    self.images.append((img_path, label))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path, label = self.images[idx]
        image = Image.open(os.path.join(self.root_dir, img_path)).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def get_visda_loaders(data_root, batch_size=64):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(VisDADataset(os.path.join(data_root, 'train'), 'image_list.txt', transform),
                              batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(VisDADataset(os.path.join(data_root, 'validation'), 'image_list.txt', transform),
                            batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(VisDADataset(os.path.join(data_root, 'test'), 'image_list.txt', transform),
                             batch_size=batch_size, shuffle=True, drop_last=True)
    
    return train_loader, val_loader, test_loader