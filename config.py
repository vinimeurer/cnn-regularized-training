from dataclasses import dataclass

@dataclass
class TrainingConfig:
    batch_size: int
    learning_rate: float
    dropout_rate: float
    weight_decay: float
    num_epochs: int = 50
    patience: int = 10  # Early stopping


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
