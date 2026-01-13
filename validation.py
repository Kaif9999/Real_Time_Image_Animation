import os
import sys
from pathlib import Path

def validate_file_path(file_path, must_exist=True, allowed_extensions=None):
    if not file_path:
        raise ValueError("File path cannot be empty")

    path = Path(file_path).resolve()

    if must_exist and not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if allowed_extensions:
        if path.suffix.lower() not in allowed_extensions:
            raise ValueError(f"Invalid file extension. Allowed: {allowed_extensions}")

    return str(path)

def validate_directory_path(dir_path, must_exist=True, create_if_missing=False):
    if not dir_path:
        raise ValueError("Directory path cannot be empty")

    path = Path(dir_path).resolve()

    if must_exist and not path.exists():
        if create_if_missing:
            path.mkdir(parents=True, exist_ok=True)
        else:
            raise FileNotFoundError(f"Directory not found: {dir_path}")

    if path.exists() and not path.is_dir():
        raise ValueError(f"Path exists but is not a directory: {dir_path}")

    return str(path)

def validate_video_source(source):
    if isinstance(source, int):
        if source < 0:
            raise ValueError("Camera device index must be non-negative")
        return source

    if isinstance(source, str):
        return validate_file_path(source, must_exist=True,
                                 allowed_extensions=['.mp4', '.avi', '.mov', '.gif'])

    raise ValueError("Video source must be an integer (camera index) or string (file path)")

def validate_checkpoint_config(checkpoint_path, config_path):
    checkpoint = validate_file_path(checkpoint_path, must_exist=True,
                                   allowed_extensions=['.tar', '.pth', '.pt'])
    config = validate_file_path(config_path, must_exist=True,
                               allowed_extensions=['.yaml', '.yml'])
    return checkpoint, config

def safe_read_config(config_path):
    import yaml
    try:
        with open(config_path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML configuration: {e}")
    except Exception as e:
        raise IOError(f"Failed to read configuration file: {e}")
