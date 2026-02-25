import pandas as pd
from pathlib import Path

def create_train_df(base_dir):
    data = []
    base_path = Path(base_dir)

    for train_label_dir in base_path.iterdir():
        if train_label_dir.is_dir():
            train_label_name = 0 if train_label_dir.name == 'benign' else 1
            for train_patient_dir in train_label_dir.iterdir():
                if train_patient_dir.is_dir():
                    train_patient_id = str(train_patient_dir.name).strip()  # 문자열 변환 + 공백 제거

                    for image_path in train_patient_dir.rglob('*.png'):
                        data.append({
                            'ID': train_patient_id,
                            'image_path': str(image_path),
                            'label': train_label_name,
                        })

    return pd.DataFrame(data)

def create_test_df(test_dir):
    data = []
    test_path = Path(test_dir)

    for test_label_dir in test_path.iterdir():
        if test_label_dir.is_dir():
            test_label_name = test_label_dir.name
            test_label_name = 0 if test_label_name == 'benign' else 1
            for test_image_path in test_label_dir.rglob('*'):
                if test_image_path.suffix.lower() in ['.png']:
                    data_name = test_image_path.stem
                    data.append({'ID': f'{data_name}', 'image_path': str(test_image_path), 'label': test_label_name})

    return pd.DataFrame(data)