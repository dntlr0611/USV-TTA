import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transform(mode='train', image_size=224):
    return A.Compose([
        A.Resize(height=image_size, width=image_size),

        # 색상/대비 변화 (다른 장비 시뮬레이션)
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.RandomGamma(gamma_limit=(70, 130), p=1.0),
        ], p=0.8),
        
        # 노이즈 추가 (장비 차이 시뮬레이션)
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2), p=1.0),
        ], p=0.7),
        
        # 블러링 (해상도 차이 시뮬레이션)
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.5),
        
        # 기하학적 변환
        A.OneOf([
            A.Rotate(limit=30, p=1.0),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=1.0),
            A.ElasticTransform(alpha=50, sigma=5, alpha_affine=10, p=1.0),
        ], p=0.6),
        
        A.HorizontalFlip(p=0.5),
        A.CoarseDropout(max_holes=3, max_height=32, max_width=32, p=0.5),

        ToTensorV2()
    ])

def get_valid_transform(mode='valid', image_size=224):
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        ToTensorV2()
    ])


def get_test_transform(mode='test', image_size=224):
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        ToTensorV2()
    ])