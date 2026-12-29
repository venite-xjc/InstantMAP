"""Decode the shared SfM frontend's int status without loading CUDA."""

# The matcher also returns signed source lines. Only this reserved status
# carries a memory diagnosis across ctypes and the isolated tracking process.
MATCHER_OOM = -1000002  # runtime/fast/matcher.cu


def frontend_error(status, message):
    if status == MATCHER_OOM:
        return RuntimeError(f'CUDA out of memory: {message}')
    return RuntimeError(message)
