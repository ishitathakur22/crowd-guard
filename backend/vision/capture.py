"""Own live OpenCV handles in a worker that can be replaced on a stalled read."""

import asyncio
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys

import cv2
import numpy as np


logger = logging.getLogger("VisionCapture")
OPEN_TIMEOUT_SEC = 8.0
READ_TIMEOUT_SEC = 2.0
CLOSE_GRACE_SEC = 0.25
MAX_FRAME_BYTES = 128 * 1024 * 1024
FRAME_HEADER = struct.Struct("!III")
EMPTY_FRAME = FRAME_HEADER.pack(0, 0, 0)


class LiveCapture:
    """Request one frame at a time and reap the current worker before reopening."""

    def __init__(self, process):
        self._process = process

    @classmethod
    async def open(cls, source, stop=None):
        try:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            logger.warning("Could not launch the live capture worker")
            return None
        capture = cls(process)
        opened = False
        try:
            # The source can include stream credentials. Pass it through the private pipe.
            source = os.fspath(source) if isinstance(source, os.PathLike) else source
            request = json.dumps(source).encode("ascii") + b"\n"
            opened = await capture._exchange(lambda: capture._open(request), OPEN_TIMEOUT_SEC, stop)
            return capture if opened else None
        except TimeoutError:
            logger.warning("Live capture open exceeded its deadline")
        except OSError:
            logger.warning("Live capture worker disconnected during open")
        finally:
            if not opened:
                await capture.close()
        return None

    def _open(self, request):
        self._process.stdin.write(request)
        self._process.stdin.flush()
        return self._process.stdout.read(1) == b"\x01"

    async def _exchange(self, exchange, timeout, stop):
        if stop is not None and stop.is_set():
            return None
        operation = asyncio.create_task(asyncio.to_thread(exchange))
        stop_wait = asyncio.create_task(stop.wait()) if stop is not None else None
        waiting = (operation,) if stop_wait is None else (operation, stop_wait)
        try:
            done, _ = await asyncio.wait(waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if stop_wait in done:
                return None
            if operation in done:
                return operation.result()
            raise TimeoutError
        finally:
            if not operation.done():
                # Cancelling a thread wait cannot stop an OpenCV call. Exiting
                # the child unblocks the pipe without releasing a handle in use.
                self._kill()
            if stop_wait is not None:
                stop_wait.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)

    async def read(self, stop):
        try:
            return await self._exchange(self._read, READ_TIMEOUT_SEC, stop) or (False, None)
        except TimeoutError:
            logger.warning("Live capture read exceeded its deadline")
        except (OSError, ValueError):
            logger.warning("Live capture worker disconnected or returned an invalid frame")
        return False, None

    def _read(self):
        stdin, stdout = self._process.stdin, self._process.stdout
        stdin.write(b"r")
        stdin.flush()
        header = stdout.read(FRAME_HEADER.size)
        if not header or header == EMPTY_FRAME:
            return False, None
        if len(header) != FRAME_HEADER.size:
            raise ValueError("Incomplete frame header")
        height, width, channels = FRAME_HEADER.unpack(header)
        size = _frame_size(height, width, channels)
        data = bytearray(size)
        if stdout.readinto(data) != size:
            raise ValueError("Incomplete frame data")
        shape = (height, width) if channels == 0 else (height, width, channels)
        return True, np.frombuffer(data, dtype=np.uint8).reshape(shape)

    def _kill(self):
        if self._process.poll() is None:
            try:
                self._process.kill()
            except ProcessLookupError:
                pass

    async def close(self):
        process = self._process
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            await asyncio.to_thread(process.wait, timeout=CLOSE_GRACE_SEC)
        except subprocess.TimeoutExpired:
            self._kill()
            await asyncio.to_thread(process.wait)
        finally:
            process.stdout.close()


def _frame_size(height, width, channels):
    size = height * width * (channels or 1)
    if channels > 4 or not 0 < size <= MAX_FRAME_BYTES:
        raise ValueError("Invalid frame dimensions")
    return size


def _capture_worker():
    commands, responses = sys.stdin.buffer, sys.stdout.buffer
    source = json.loads(commands.readline())
    capture = cv2.VideoCapture(source)
    try:
        opened = capture.isOpened()
        responses.write(b"\x01" if opened else b"\x00")
        responses.flush()
        if not opened:
            return
        while commands.read(1) == b"r":
            success, frame = capture.read()
            if not success or frame is None:
                responses.write(EMPTY_FRAME)
            else:
                if frame.dtype != np.uint8 or frame.ndim not in (2, 3):
                    return
                height, width = frame.shape[:2]
                channels = frame.shape[2] if frame.ndim == 3 else 0
                if frame.nbytes != _frame_size(height, width, channels):
                    return
                frame = np.ascontiguousarray(frame)
                responses.write(FRAME_HEADER.pack(height, width, channels))
                responses.write(memoryview(frame).cast("B"))
            responses.flush()
    finally:
        capture.release()


if __name__ == "__main__":
    _capture_worker()
