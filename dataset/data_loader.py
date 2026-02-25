from torch.utils.data import DataLoader
from .ultrasound_dataset import UltraSoundDataset

def get_source_loader(df, transform, batch_size=32, num_workers=4, shuffle=True):
    dataset = UltraSoundDataset(df, transform, mode='train')
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

def get_target_loader(df, transform, batch_size=32, num_workers=4, shuffle=True, drop_last=True):
    dataset = UltraSoundDataset(df, transform, mode='test')
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )