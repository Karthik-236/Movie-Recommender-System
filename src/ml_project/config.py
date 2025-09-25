from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelConfig:
    model_name: str = "random_forest"  # or "logistic_regression"
    random_state: int = 42
    n_jobs: int = -1
    hyperparams: Dict[str, object] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    cv_folds: int = 5
    scoring: str = "roc_auc"
    save_dir: str = "artifacts/default"
    model_config: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 42
    stratify: bool = True
    verbose: int = 1


