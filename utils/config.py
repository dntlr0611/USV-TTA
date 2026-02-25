# utils/config.py
import yaml
from types import SimpleNamespace

def load_config(config_path):
    """YAML 설정 파일 로드 및 네임스페이스로 변환"""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return dict_to_namespace(config_dict)

def dict_to_namespace(d):
    """딕셔너리를 네임스페이스로 재귀적 변환"""
    namespace = SimpleNamespace()
    for key, value in d.items():
        if isinstance(value, dict):
            setattr(namespace, key, dict_to_namespace(value))
        else:
            setattr(namespace, key, value)
    return namespace