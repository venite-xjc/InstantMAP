"""Compatibility exports. New code should use instantmap.system.trainers."""
from ..system.trainers import Result, Trainer, export_gaussians, register_backend, resolve_backend, run

__all__ = ["run", "export_gaussians", "register_backend", "resolve_backend", "Trainer", "Result"]
