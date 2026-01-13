import yaml
from pathlib import Path
from typing import Dict, Any

class ConfigManager:
    def __init__(self, config_path=None):
        self.config = {}
        if config_path:
            self.load_config(config_path)

    def load_config(self, config_path: str) -> Dict[str, Any]:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        if not path.suffix in ['.yaml', '.yml']:
            raise ValueError(f"Invalid configuration file format. Expected YAML, got: {path.suffix}")

        try:
            with open(path, 'r') as f:
                self.config = yaml.load(f, Loader=yaml.FullLoader)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML configuration: {e}")
        except Exception as e:
            raise IOError(f"Failed to read configuration: {e}")

        return self.config

    def validate_model_config(self) -> bool:
        required_keys = ['model_params']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required configuration key: {key}")

        model_params = self.config['model_params']
        required_model_keys = ['generator_params', 'kp_detector_params', 'common_params']

        for key in required_model_keys:
            if key not in model_params:
                raise ValueError(f"Missing required model parameter: {key}")

        return True

    def get(self, key: str, default=None):
        return self.config.get(key, default)

    def set(self, key: str, value: Any):
        self.config[key] = value

    def save_config(self, output_path: str):
        try:
            with open(output_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
        except Exception as e:
            raise IOError(f"Failed to save configuration: {e}")

    def get_nested(self, *keys, default=None):
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        return value

    def merge_config(self, other_config: Dict[str, Any]):
        self._deep_merge(self.config, other_config)

    def _deep_merge(self, base: Dict, update: Dict):
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value
