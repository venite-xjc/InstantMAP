"""Static resources shared by the desktop service and the standard-library phone bridge."""
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[2] / 'frontend'
DESKTOP = frozenset(('index.html', 'app.js', 'library.js', 'studio.css', 'scene.js', 'gscontrols.js',
                     'garden.js', 'garden.bin', 'review.js', 'mark.svg', 'InstantMAP.png'))
PHONE = frozenset(('phone.html', 'phone.css', 'stream.css', 'phone.js', 'socket.js',
                   'scene.js', 'gscontrols.js'))


def asset(name: str, *, phone: bool = False) -> Optional[Path]:
    """Resolve a single allowlisted file relative to the installation, independent of cwd."""
    if name not in (PHONE if phone else DESKTOP):
        return None
    path = ROOT / name
    if path.is_symlink() or not path.is_file():
        return None
    return path
