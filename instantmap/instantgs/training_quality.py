"""Read the last full-resolution prediction of each training camera."""

from collections import defaultdict
import math


def last_visits(split, plan, first, stop):
    """Return model-row indices, not shuffled batch IDs or camera UIDs.

    The native plan uses the resident target address. An address is valid
    only within this training state, and must identify a unique input.
    """
    model_rows = {}
    for index, camera in zip(split.indices, split.cameras, strict=True):
        ptr = camera.original_image.data_ptr()
        model_rows[ptr] = int(index) if ptr not in model_rows else None

    visits = {}
    for step, slot, ptr in plan:
        index = model_rows.get(ptr)
        if index is None or not first <= step < stop:
            continue
        if index not in visits or (step, slot) > visits[index]:
            visits[index] = (step, slot)
    return visits


class TrainingScores:
    """Collect small reductions on the training stream, with one CPU copy."""

    def __init__(self, state, split, first, stop, *, patches):
        import torch
        visits = last_visits(split, state.quality_plan(), first, stop)
        self.by_step = defaultdict(list)
        self.rows = []
        for row, (index, (step, slot)) in enumerate(sorted(visits.items())):
            self.by_step[step].append((slot, row))
            self.rows.append((index, step))
        width = 2 + (12 * 16 if patches else 0)
        self.output = torch.empty((len(visits), width), device='cuda', dtype=torch.float32)

    def collect(self, state, step):
        # train_step has enqueued its render. The next step reuses this buffer.
        for slot, row in self.by_step.get(step, ()):
            state.record_quality(step, slot, self.output, row)

    def report(self):
        return make_report(self.rows, self.output.cpu().numpy())


def make_report(rows, output):
    samples = []
    for (index, step), values in zip(rows, output, strict=True):
        p, s = map(float, values[:2])
        if not (math.isfinite(p) and math.isfinite(s)):
            continue
        row = dict(index=index, step=step, psnr=round(p, 3), ssim=round(s, 5))
        if len(values) > 2:
            # The phone path uses a 1280 x 720 image and channel-wise sums.
            row['cells'] = values[2:].reshape(12, 16) / (80 * 60 * 3)
        samples.append(row)
    return dict(source='training_rgb', per_view=samples)
