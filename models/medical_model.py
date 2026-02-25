import torch
import torch.nn as nn
import timm
import os

class BinaryClassificationModel(nn.Module):
    def __init__(self, model_name='resnet50', num_classes=1, pretrained=False, checkpoint_path=None):
        super(BinaryClassificationModel, self).__init__()
        
        self.model_name = model_name
        self.is_densenet = 'densenet' in model_name.lower()
        
        print(f"Loading {model_name} model...")
        
        if self.is_densenet:
            # ✅ STEP 1: 빈 모델 생성
            self.model = timm.create_model(model_name, pretrained=False)
            
            # ✅ STEP 2: Classifier 교체 (학습 시와 동일한 구조로 먼저 만들기)
            if hasattr(self.model, 'fc'):
                in_features = self.model.fc.in_features
                self.model.fc = nn.Sequential(
                    nn.Linear(in_features, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.4),
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, num_classes),                
                )
                print(f"    📐 FC 레이어 구성: {in_features} → 512 → 256 → {num_classes}")
                
            elif hasattr(self.model, 'classifier'):
                in_features = self.model.classifier.in_features
                self.model.classifier = nn.Sequential(
                    nn.Linear(in_features, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.4),
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, num_classes),                 
                )
                print(f"    📐 Classifier 레이어 구성: {in_features} → 512 → 256 → {num_classes}")
            
            # ✅ STEP 3: 학습된 체크포인트만 로드
            if checkpoint_path and os.path.exists(checkpoint_path):
                print(f"Loading trained checkpoint from {checkpoint_path}")
                try:
                    try:
                        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                    except:
                        print("    ⚠️ weights_only=True failed, trying weights_only=False...")
                        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                    
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                    
                    # 'model.' prefix 제거
                    new_state_dict = {}
                    for key, value in state_dict.items():
                        if key.startswith('model.'):
                            new_key = key.replace('model.', '', 1)
                            new_state_dict[new_key] = value
                        else:
                            new_state_dict[key] = value
                    
                    # 학습된 가중치 로드
                    missing_keys, unexpected_keys = self.model.load_state_dict(new_state_dict, strict=False)
                    
                    print(f"    ✅ Trained checkpoint loaded!")
                    print(f"    ❌ Missing keys: {len(missing_keys)}")
                    if len(missing_keys) > 0:
                        print(f"        예: {list(missing_keys)[:5]}")
                    print(f"    ⚠️ Unexpected keys: {len(unexpected_keys)}")
                    if len(unexpected_keys) > 0:
                        print(f"        예: {list(unexpected_keys)[:5]}")

                except Exception as e:
                    print(f"    ❌ 체크포인트 로딩 실패: {e}")
                    import traceback
                    traceback.print_exc()
        
        else:
            # ResNet 등: backbone/classifier 분리 구조
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            
            in_features = self.backbone.num_features
            
            self.classifier = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(512, num_classes),
            )
            
            print(f"    📐 FC 레이어 구성: {in_features} → 512 → {num_classes}")

            if checkpoint_path and os.path.exists(checkpoint_path):
                print(f"Loading checkpoint from {checkpoint_path}")
                try:
                    try:
                        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                    except:
                        print("    ⚠️ weights_only=True failed, trying weights_only=False...")
                        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                    
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                    
                    # Key mapping for ResNet
                    new_state_dict = {}
                    for key, value in state_dict.items():
                        if key.startswith('model.fc.'):
                            new_key = key.replace('model.fc.', 'classifier.')
                        elif key.startswith('model.'):
                            new_key = key.replace('model.', 'backbone.')
                        elif key.startswith('backbone.') or key.startswith('classifier.'):
                            new_key = key
                        else:
                            new_key = key
                        new_state_dict[new_key] = value
                    
                    missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=False)
                    
                    print(f"    ❌ Missing keys: {len(missing_keys)}")
                    print(f"    ⚠️ Unexpected keys: {len(unexpected_keys)}")
                    print("    ✅ 체크포인트 로딩 완료!")

                except Exception as e:
                    print(f"    ❌ 체크포인트 로딩 실패: {e}")
        
        print("    🎯 모델 초기화 완료!")

    def forward(self, x):
        """Standard forward pass"""
        if self.is_densenet:
            return self.model(x)
        else:
            features = self.backbone(x)
            return self.classifier(features)

    def get_feature_extractor(self):
        """TTA를 위해 특징 추출기 부분만 반환"""
        if self.is_densenet:
            backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
            
            backbone_dict = backbone.state_dict()
            model_dict = self.model.state_dict()
            
            # Filter out classifier/fc weights
            filtered_dict = {k: v for k, v in model_dict.items() 
                            if k in backbone_dict and 'classifier' not in k and 'fc' not in k}
            
            backbone_dict.update(filtered_dict)
            backbone.load_state_dict(backbone_dict, strict=False)
            
            return backbone
        else:
            return self.backbone

    def get_classifier(self):
        """TTA를 위해 분류기 부분만 반환"""
        if self.is_densenet:
            if hasattr(self.model, 'fc'):
                return self.model.fc
            elif hasattr(self.model, 'classifier'):
                return self.model.classifier
            else:
                raise AttributeError("Model doesn't have 'fc' or 'classifier' attribute")
        else:
            return self.classifier
    
    def extract_features(self, x):
        """입력에서 특징을 추출합니다 (분류 없이)"""
        with torch.no_grad():
            if self.is_densenet:
                backbone = self.get_feature_extractor()
                return backbone(x)
            else:
                return self.backbone(x)
    
    def classify_features(self, features):
        """추출된 특징을 분류합니다"""
        if self.is_densenet:
            classifier = self.get_classifier()
            return classifier(features)
        else:
            return self.classifier(features)
        
    def get_feature_dim(self):
        """특징 차원을 반환합니다"""
        if self.is_densenet:
            temp_backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
            return temp_backbone.num_features
        else:
            return self.backbone.num_features