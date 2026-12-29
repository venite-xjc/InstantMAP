"""Small return stream for the camera socket. Only the mapper touches live models."""
import asyncio
import logging
import struct
from dataclasses import dataclass
from queue import Full
from time import monotonic


@dataclass(frozen=True)
class PreviewFrame:
    capture: object
    mode: str
    request_id: int

    def draw(self, task, viewer):
        # A job can outlive a phone and contain several previous models. Never
        # follow the desktop's selected model during a supplemental capture.
        if task.stop.is_set() or self.capture.finish.is_set():
            return None
        if self.capture is task.phone:
            if task.metrics.get('state') != 'live':
                return None
        else:
            extra = task.extra
            preview = extra.preview if extra and extra.phone is self.capture else None
            if not preview or not preview.available or preview.id != self.capture.archive.id:
                return None
            viewer = preview.gs.viewer
        if self.mode == 'sfm':
            from .geometry import live_packet
            data = live_packet(viewer, compact=True)
            frame = viewer.gs.sink.frame_ids[-1]
        else:
            data, meta = viewer.render(dict(frame=-1, width=512, quality=74))
            frame = meta['frame']
        # IMV1, per-image flow-control ID, payload type and most recent camera.
        return struct.pack('<4I', 0x31564D49, self.request_id, 1 if self.mode == 'sfm' else 2,
                           int(frame)) + data


def request(meta):
    mode, number = meta.get('preview'), meta.get('preview_id')
    if mode in ('sfm', 'gs') and type(number) is int and 0 < number < 2**31:
        return mode, number


class PhonePreview:
    """One request in flight. Camera ACKs do not wait for a render or a download."""

    def __init__(self, hub, socket, authorized):
        self.hub, self.socket, self.authorized = hub, socket, authorized
        self.pending = self.current = self.sent = None
        self.next_at = 0.

    def update(self, capture, requested):
        self.current = PreviewFrame(capture, *requested) if requested else None
        if (not self.current or self.current == self.sent or
                (self.pending and not self.pending.done()) or monotonic() < self.next_at):
            return
        job = self.hub.current
        if (not self.authorized(capture) or not job or not job.metrics.get('ready')
                or not job.commands.empty()):
            return
        # Skip busy slices. Repeating the same request ID in the upload grants
        # just one reply, even if there are several photos already in transit.
        self.next_at = monotonic() + (.32 if self.current.mode == 'sfm' else .12)
        self.pending = asyncio.create_task(self._send(self.current))

    async def _send(self, frame):
        try:
            if frame != self.current or not self.authorized(frame.capture):
                return
            future = self.hub.render(frame)
            data = await asyncio.wait_for(asyncio.wrap_future(future), 1.)
            if data and frame == self.current and self.authorized(frame.capture):
                await self.socket.send_bytes(data)
                self.sent = frame
        except (Full, asyncio.TimeoutError, OSError, RuntimeError):
            # Busy renderer, expired capture or connection closed during send.
            pass
        except Exception:
            logging.exception('Unable to prepare phone preview')

    async def close(self):
        if self.pending:
            self.pending.cancel()
            await asyncio.gather(self.pending, return_exceptions=True)
