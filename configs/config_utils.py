import yaml
import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

@dataclass
class DataConfig:
    data_dir: str
    scale: int
    patch_size: int
    batch_size: int = 16
    num_workers: int = 4

@dataclass
class ModelConfig:
    num_feat: int
    num_block: int
    scale: int

@dataclass
class TrainConfig:
    num_epochs: int
    lr_g: float
    lr_d: float
    beta1: float
    beta2: float
    lr_milestones: List[int]
    lr_gamma: float
    log_interval: int = 10
    save_interval: int = 50

@dataclass
class LossConfig:
    pixel_weight: float
    perceptual_weight: float
    ssim_weight: float
    lpips_weight: float
    adversarial_weight: float
    gan_type: str

@dataclass
class OutputConfig:
    output_dir: str
    resume: Optional[str] = None

@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    loss: LossConfig
    output: OutputConfig

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create Config instance from dictionary."""
        return cls(
            data=DataConfig(**config_dict['data']),
            model=ModelConfig(**config_dict['model']),
            train=TrainConfig(**config_dict['train']),
            loss=LossConfig(**config_dict['loss']),
            output=OutputConfig(**config_dict['output'])
        )

def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file and convert to Config dataclass.
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Configuration as Config dataclass
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Convert to Config dataclass
    config = Config.from_dict(config_dict)
    
    return config

def save_config(config: Config, save_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dataclass
        save_path: Path to save the configuration
    """
    # Convert dataclass to dict
    from dataclasses import asdict
    config_dict = asdict(config)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)

def merge_configs(base_config: Config, override_config: Config) -> Config:
    """
    Merge two configurations, with override_config taking precedence.
    
    Args:
        base_config: Base configuration
        override_config: Configuration to override base
    
    Returns:
        Merged configuration
    """
    from dataclasses import asdict, replace
    
    # Convert to dicts for merging
    base_dict = asdict(base_config)
    override_dict = asdict(override_config)
    
    # Merge dictionaries
    merged_dict = {**base_dict, **override_dict}
    
    # Convert back to Config
    return Config.from_dict(merged_dict)