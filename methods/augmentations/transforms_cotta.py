import torch
import torchvision.transforms as transforms

def get_tta_transforms(dataset_name):
    if "ultrasound" in dataset_name.lower() or "medical" in dataset_name.lower():
        return MedicalTTATransform()
    else:
        return StandardTTATransform()

class MedicalTTATransform:
    def __init__(self):
        self.transforms = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    
    def __call__(self, x):
        device = x.device
        if x.dim() == 4:
            x_pil = transforms.ToPILImage()(x[0].cpu())
        else:
            x_pil = transforms.ToPILImage()(x.cpu())
        
        aug_idx = torch.randint(0, len(self.transforms), (1,)).item()
        augmented = self.transforms[aug_idx](x_pil)
        augmented_tensor = transforms.ToTensor()(augmented).to(device)
        
        if x.dim() == 4:
            return augmented_tensor.unsqueeze(0)
        else:
            return augmented_tensor

class StandardTTATransform:
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ])
    
    def __call__(self, x):
        device = x.device
        if x.dim() == 4:
            return self.transform(x[0].cpu()).unsqueeze(0).to(device)
        else:
            return self.transform(x.cpu()).to(device)
