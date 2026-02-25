import torch
import torch.nn as nn
import timm
import os

class BinaryClassificationModel_dense(nn.Module):
    def __init__(self, model_name='densenet121', num_classes=1, pretrained=False, checkpoint_path='/data_local/code/bus_clip/weights/pretrained/path/DenseNet121.pt'):
        super(BinaryClassificationModel_dense, self).__init__()
        
        self.model_name = model_name  # Store for potential future use
        
        print(f"Loading {model_name} model...")
        # Create model using the original self.model approach
        self.model = timm.create_model(model_name, pretrained=False)
        
        # Load pretrained weights
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            try:
                # Try loading with weights_only=False first since the checkpoint seems to have issues
                try:
                    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                except:
                    print("    ⚠️ weights_only=True failed, trying weights_only=False...")
                    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                
                # Handle different checkpoint formats
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # Load state dict
                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                
                print("\n    📊 로딩 결과 분석:")
                print(f"    ❌ Missing keys: {len(missing_keys)}")
                if missing_keys:
                    print(f"        {missing_keys[:5]}...")  # Show first 5
                print(f"    ⚠️ Unexpected keys: {len(unexpected_keys)}")
                if unexpected_keys:
                    print(f"        {unexpected_keys[:5]}...")  # Show first 5
                    
                if not missing_keys and not unexpected_keys:
                    print("    🎉 완벽하게 로딩되었습니다!")
                elif len(missing_keys) <= 5 and len(unexpected_keys) <= 5:
                    print("    ✅ 대부분 성공적으로 로딩되었습니다!")
                else:
                    print("    ⚠️ 일부 키가 맞지 않지만 로딩을 계속합니다.")
                print("    ✅ 체크포인트 로딩 완료!")

            except Exception as e:
                print(f"    ❌ 체크포인트 로딩 실패: {e}")
        
        # Modify classifier with enhanced structure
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
            print(f"    📐 FC 레이어 구성: {in_features} → 512 → 256 → {num_classes} (BatchNorm1d 포함)")
            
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
            print(f"    📐 Classifier 레이어 구성: {in_features} → 512 → 256 → {num_classes} (BatchNorm1d 포함)")
        
        print("    🎯 모델 초기화 완료!")

    def forward(self, x):
        """Standard forward pass"""
        return self.model(x)

    def get_feature_extractor(self):
        """
        TTA를 위해 특징 추출기 부분만 반환합니다.
        이 방법은 ACS와 같은 TTA 메서드에서 사용됩니다.
        """
        # Create backbone by removing classifier
        backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
        
        # Copy weights from self.model to backbone (excluding classifier/fc)
        backbone_dict = backbone.state_dict()
        model_dict = self.model.state_dict()
        
        # Filter out classifier/fc weights
        filtered_dict = {k: v for k, v in model_dict.items() 
                        if k in backbone_dict and 'classifier' not in k and 'fc' not in k}
        
        backbone_dict.update(filtered_dict)
        backbone.load_state_dict(backbone_dict, strict=False)
        
        return backbone

    def get_classifier(self):
        """
        TTA를 위해 분류기 부분만 반환합니다.
        이 방법은 ACS와 같은 TTA 메서드에서 사용됩니다.
        """
        if hasattr(self.model, 'fc'):
            return self.model.fc
        elif hasattr(self.model, 'classifier'):
            return self.model.classifier
        else:
            raise AttributeError("Model doesn't have 'fc' or 'classifier' attribute")
    
    def extract_features(self, x):
        """
        입력에서 특징을 추출합니다 (분류 없이).
        디버깅이나 특징 분석에 유용합니다.
        """
        with torch.no_grad():
            backbone = self.get_feature_extractor()
            return backbone(x)
    
    def classify_features(self, features):
        """
        추출된 특징을 분류합니다.
        TTA 메서드에서 유용할 수 있습니다.
        """
        classifier = self.get_classifier()
        return classifier(features)
        
    def get_feature_dim(self):
        """
        특징 차원을 반환합니다.
        TTA 메서드 초기화에 유용합니다.
        """
        # Create temporary backbone to get feature dimension
        temp_backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
        return temp_backbone.num_features