"""XboxTrain: train neural networks on an Xbox Series S GPU, driven from your PC."""
from .client import MLP, XboxTrainer, XboxError

__version__ = "0.1.0"
__all__ = ["MLP", "XboxTrainer", "XboxError"]
