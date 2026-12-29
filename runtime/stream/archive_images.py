"""Enumerate a completed phone capture without caching mutable filesystem state."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import stat


def pictures(capture):
    folder = capture / 'images'
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        try:
            root = os.open(capture, flags)
            stack.callback(os.close, root)
            fd = os.open('images', flags, dir_fd=root)
            stack.callback(os.close, fd)
        except OSError as exc:
            raise ValueError('Expected a local capture images directory') from exc

        names = sorted(n for n in os.listdir(fd) if n.lower().endswith(('.jpg', '.jpeg', '.png')))
        if not 3 <= len(names) <= 4096:
            raise ValueError(f'v10 requires 3 to 4096 input images, got {len(names)}')

        def check(indices):
            for i in indices:
                name = names[i]
                # A single lookup gives us type and length. Keep the parent
                # directory pinned and never follow links to other files.
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if (name != f'{i:08}.jpg' or not stat.S_ISREG(info.st_mode)
                        or not info.st_size):
                    raise ValueError(f'Missing or invalid archived JPEG at index {i}')

        if len(names) < 64:
            check(range(len(names)))
        else:
            # Hide network round trips without creating one future per photo.
            chunk = (len(names) + 7) // 8
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(check, (range(i, min(i + chunk, len(names)))
                                      for i in range(0, len(names), chunk))))
    return [folder / name for name in names]
