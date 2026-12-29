"""InstantGS integration. Native training is loaded lazily on the selected GPU."""
from .trainer import TrainedScene, train
from .gaussian import export_gaussians

__all__ = ["train", "TrainedScene", "export_gaussians"]
