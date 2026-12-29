"""Application orchestration. The SSH client and option parsing need no GPU packages."""
from .pipeline import execute

__all__ = ["execute"]
