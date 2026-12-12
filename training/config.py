"""Central and hardware-aware configuration for OSACT5 Transformer experiments."""
from dataclasses import dataclass, asdict

SEED = 42

MODELS = {
    "MARBERT": "UBC-NLP/MARBERT",
    "AraBERTv02-twitter": "aubmindlab/bert-base-arabertv02-twitter",
    "mBERT": "bert-base-multilingual-cased",
}

TASKS = {
    "A_offensive": {
        "ycol": "y_off",
        "labels": ["NOT_OFF", "OFF"],
        "description": "Subtask A: Offensive Language Detection",
    },
    "B_hate": {
        "ycol": "y_hs",
        "labels": ["NOT_HS", "HS"],
        "description": "Subtask B: Hate Speech Detection",
    },
}

# Hardware-aware profiles preserving lr, epochs, seed, warmup, weight_decay, and max_length
MODEL_BACKEND_POLICY = {
    "MARBERT": {
        "allow_mps": True,
        "mps": {"batch_size": 2, "gradient_accumulation_steps": 8, "gradient_checkpointing": True},
        "cuda": {"batch_size": 16, "gradient_accumulation_steps": 1, "gradient_checkpointing": False},
    },
    "AraBERTv02-twitter": {
        "allow_mps": True,
        "mps": {"batch_size": 4, "gradient_accumulation_steps": 4, "gradient_checkpointing": True},
        "cuda": {"batch_size": 16, "gradient_accumulation_steps": 1, "gradient_checkpointing": False},
    },
    "mBERT": {
        "allow_mps": False,  # Disabled by default: verified OOM on 6.77 GB macOS MPS pool
        "mps": {"batch_size": 2, "gradient_accumulation_steps": 8, "gradient_checkpointing": True},
        "cuda": {"batch_size": 16, "gradient_accumulation_steps": 1, "gradient_checkpointing": False},
    },
}


@dataclass
class TrainConfig:
    learning_rate: float = 2e-5
    batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    epochs: int = 5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 128
    early_stopping_patience: int = 2
    seed: int = SEED

    def to_dict(self) -> dict:
        return asdict(self)


def apply_hardware_profile(cfg: TrainConfig, model_key: str, backend: str) -> TrainConfig:
    """Apply hardware-specific batch/gradient settings without altering scientific hyperparameters."""
    policy = MODEL_BACKEND_POLICY.get(model_key, {})
    if backend in ("cuda", "mps") and backend in policy:
        hp = policy[backend]
        cfg.batch_size = hp["batch_size"]
        cfg.gradient_accumulation_steps = hp["gradient_accumulation_steps"]
        cfg.gradient_checkpointing = hp["gradient_checkpointing"]
        if backend == "mps":
            cfg.eval_batch_size = min(cfg.eval_batch_size, 16)
    return cfg
