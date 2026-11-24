"""Opt-in, caller-owned camera observations and video products."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from collections import deque
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, Sequence

from PIL.Image import Image

from .realtime import _RealtimeWindow


_MAX_MP4_BYTES = 8 * 1024 * 1024
_MAX_ENCODE_PIXELS = 128 * 1024 * 1024
_MAX_FRAME_DIMENSION = 4096
_ENCODE_TIMEOUT_SECONDS = 15
# Leave space for the timeline in the supplemental workspace record.
_MAX_REALTIME_PNG_BYTES = 28 * 1024 * 1024
_MAX_REALTIME_FRAME_BYTES = 5 * 1024 * 1024
_MAX_REALTIME_PNG_FILES = 1023


class _EncodingFailure(Exception):
    pass


class _RealtimePngBuffer(BytesIO):
    def write(self, data):
        if self.tell() + len(data) > _MAX_REALTIME_FRAME_BYTES:
            raise _EncodingFailure('png_byte_limit')
        return super().write(data)


@dataclass(frozen=True)
class ActionTransition:
    """Final images and optionally sampled or encoded footage for one agent."""

    attempt: int
    step: int
    last: dict[int, Image]
    frames: dict[int, tuple[bytes, ...]] = field(default_factory=dict)
    mp4: dict[int, bytes] = field(default_factory=dict)
    playback_fps: float | None = None
    video_errors: dict[int, str] = field(default_factory=dict)
    kind: str | None = None
    timeline: dict[int, tuple[dict[str, int | float], ...]] = field(default_factory=dict)
    history_truncated: bool = False


@dataclass(frozen=True)
class VideoStepResult:
    """The regular ArkEnv step result plus independently owned visuals."""

    obs: dict[int, dict]
    reward: dict[Any, Any]
    done: dict[Any, bool]
    info: dict[str, Any]
    transitions: dict[int, ActionTransition]


@dataclass(frozen=True)
class RealtimeObservationResult:
    """Latest raw observations, their realtime token, and optional camera footage."""

    obs: dict[int, dict]
    realtime: dict[str, Any]
    transitions: dict[int, ActionTransition]


def encode_realtime_window(
    window: _RealtimeWindow,
    agent_ids: dict[int, int],
    camera_ids: tuple[int, ...] | None = None,
    *,
    observed: dict[int, dict] | None = None,
) -> dict[int, dict]:
    """Encode retained camera references off the Unity owner thread."""
    remaining_bytes = _MAX_REALTIME_PNG_BYTES
    remaining_files = _MAX_REALTIME_PNG_FILES
    truncated = window.history_truncated
    encoded = []
    candidates = deque(window.snapshots)
    latest_first = True
    while candidates:
        # Give terminal/latest the first claim on the budget, then balance the
        # remaining samples between early motion and the most recent motion.
        snapshot = candidates.pop() if latest_first else candidates.popleft()
        latest_first = not latest_first
        bundle = []
        size = 0
        for ml_id, camera, image in snapshot.images:
            if camera_ids is not None and camera not in camera_ids:
                continue
            try:
                with _RealtimePngBuffer() as output:
                    image.copy().save(output, format='PNG', compress_level=1)
                    png = output.getvalue()
            except _EncodingFailure:
                truncated = True
                continue
            if size + len(png) > remaining_bytes or len(bundle) >= remaining_files:
                truncated = True
                if encoded:
                    # Keep cameras together on subsequent samples. For a very
                    # large latest sample, return the cameras which do fit.
                    bundle = []
                    break
                continue
            bundle.append((ml_id, camera, png))
            size += len(png)
        if bundle:
            encoded.append((snapshot, bundle))
            remaining_bytes -= size
            remaining_files -= len(bundle)

    def empty_archive():
        return {
            'cameras': {}, 'kind': 'realtime_window', 'timeline': {},
            'history_truncated': truncated,
        }

    archives = {}
    if truncated:
        archives = {
            int(agent_ids.get(ml_id, ml_id)): empty_archive()
            for ml_id, obs in (observed or {}).items() if any(obs.get('vis') or [])
        }
    for snapshot, bundle in sorted(encoded, key=lambda pair: pair[0].sequence):
        for ml_id, camera, png in bundle:
            uid = int(agent_ids.get(ml_id, ml_id))
            archive = archives.setdefault(uid, empty_archive())
            archive['cameras'].setdefault(camera, []).append(png)
            archive['timeline'].setdefault(camera, []).append({
                'observation_seq': snapshot.sequence,
                'simulation_time_seconds': snapshot.time_seconds,
                'simulation_tick': snapshot.tick,
            })
    for archive in archives.values():
        for key in ('cameras', 'timeline'):
            archive[key] = {camera: tuple(values) for camera, values in archive[key].items()}
    return archives


def _find_ffmpeg() -> str:
    ffmpeg = shutil.which(os.environ.get('AGENTARK_FFMPEG') or 'ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('MP4 output requires ffmpeg on PATH or AGENTARK_FFMPEG pointing to the executable')
    return ffmpeg


@dataclass(frozen=True)
class _VideoOptions:
    video: str
    camera_ids: tuple[int, ...] | None
    frame_stride: int
    playback_fps: float | None
    ffmpeg: str | None

    @classmethod
    def validate(
        cls,
        video: str,
        camera_ids: Sequence[int] | None,
        frame_stride: int,
        playback_fps: float | None,
        camera_count: int | None,
    ) -> _VideoOptions:
        if video not in ('none', 'frames', 'mp4', 'both'):
            raise ValueError("video must be 'none', 'frames', 'mp4', or 'both'")
        if camera_ids is not None:
            if not isinstance(camera_ids, Sequence) or isinstance(camera_ids, (str, bytes, bytearray)):
                raise ValueError('camera_ids must be a sequence of distinct non-negative integer camera IDs')
            camera_ids = tuple(camera_ids)
            if any(type(camera_id) is not int or camera_id < 0 for camera_id in camera_ids):
                raise ValueError('camera_ids must be a sequence of distinct non-negative integer camera IDs')
            if len(set(camera_ids)) != len(camera_ids):
                raise ValueError('camera_ids must be distinct')
            if camera_count is not None and any(camera_id >= camera_count for camera_id in camera_ids):
                raise ValueError(f'camera_ids must be smaller than the environment camera count ({camera_count})')
        if type(frame_stride) is not int or frame_stride < 1:
            raise ValueError('frame_stride must be a positive integer')

        encode = video in ('mp4', 'both')
        if playback_fps is not None:
            if not encode:
                raise ValueError('playback_fps applies only to MP4 output')
            if type(playback_fps) not in (int, float) or not 1 <= playback_fps <= 60:
                raise ValueError('playback_fps must be a number from 1 to 60')
        return cls(
            video, camera_ids, frame_stride,
            float(playback_fps if playback_fps is not None else 12) if encode else None,
            _find_ffmpeg() if encode else None,
        )


def _sample_frames(frames: tuple, stride: int) -> tuple:
    sampled = frames[::stride]
    if frames and (len(frames) - 1) % stride:
        return (*sampled, frames[-1])
    return sampled


def capture_transitions(
    observations: dict[int, dict],
    archives: dict[int, dict],
    *,
    attempt: int,
    step: int,
    options: _VideoOptions,
    default_kind: str | None = None,
    history_truncated: bool = False,
) -> dict[int, ActionTransition]:
    transitions = {}
    for agent_id, observation in observations.items():
        cameras = observation.get('vis') or []
        if not any(cameras):
            continue
        selected = options.camera_ids if options.camera_ids is not None else range(len(cameras))
        last = {camera: cameras[camera][-1].copy() for camera in selected if camera < len(cameras) and cameras[camera]}
        record = archives.get(agent_id, {})
        archive = record.get('cameras', {})
        frames = {
            camera: _sample_frames(archive[camera], options.frame_stride)
            for camera in selected if camera in archive
        } if options.video != 'none' else {}
        timeline = record.get('timeline', {})
        sampled_timeline = {
            camera: _sample_frames(timeline[camera], options.frame_stride)
            for camera in frames if camera in timeline
        }
        transitions[agent_id] = ActionTransition(
            attempt, step, last, frames,
            kind=record.get('kind', default_kind),
            timeline=sampled_timeline,
            history_truncated=record.get('history_truncated', history_truncated),
        )
    return transitions


def _pixel_cost(frames: tuple[bytes, ...]) -> int:
    pixels = 0
    for frame in frames:
        width, height = struct.unpack_from('>II', frame, 16)
        if max(width, height) > _MAX_FRAME_DIMENSION:
            return _MAX_ENCODE_PIXELS + 1
        pixels += width * height
    return pixels


def _encode_mp4(ffmpeg: str, frames: tuple[bytes, ...], *, fps: float, max_bytes: int, timeout: float) -> bytes:
    with TemporaryDirectory(prefix='agentark-video-') as directory:
        output = Path(directory) / 'clip.mp4'
        process = subprocess.run(
            [ffmpeg, '-hide_banner', '-loglevel', 'quiet', '-nostats', '-progress', 'pipe:1', '-framerate', str(fps),
             '-f', 'image2pipe', '-c:v', 'png', '-threads', '1', '-i', 'pipe:0',
             '-an', '-filter_threads', '1', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
             '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '24',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-fs', str(max_bytes + 1),
             str(output)],
            input=b''.join(frames), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if process.returncode or not output.is_file():
            raise _EncodingFailure('encoder_failed')
        frame_counts = [line.removeprefix(b'frame=').strip() for line in process.stdout.splitlines() if line.startswith(b'frame=')]
        if not frame_counts or not frame_counts[-1].isdigit():
            raise _EncodingFailure('encoder_failed')
        if output.stat().st_size > max_bytes or int(frame_counts[-1]) != len(frames):
            raise _EncodingFailure('mp4_byte_limit')
        return output.read_bytes()


def encode_transitions(transitions: dict[int, ActionTransition], options: _VideoOptions) -> dict[int, ActionTransition]:
    if options.ffmpeg is None or options.playback_fps is None:
        return transitions

    deadline = monotonic() + _ENCODE_TIMEOUT_SECONDS
    pixels_remaining = _MAX_ENCODE_PIXELS
    bytes_remaining = _MAX_MP4_BYTES
    encoded = {}
    for agent_id, transition in transitions.items():
        mp4 = {}
        errors = {}
        for camera, frames in transition.frames.items():
            pixels = _pixel_cost(frames)
            timeout = deadline - monotonic()
            if pixels > pixels_remaining or bytes_remaining <= 0:
                errors[camera] = 'encode_limit'
                continue
            if timeout <= 0:
                errors[camera] = 'encode_timeout'
                continue
            pixels_remaining -= pixels
            try:
                mp4[camera] = _encode_mp4(
                    options.ffmpeg, frames, fps=options.playback_fps, max_bytes=bytes_remaining, timeout=timeout,
                )
                bytes_remaining -= len(mp4[camera])
            except subprocess.TimeoutExpired:
                errors[camera] = 'encode_timeout'
            except _EncodingFailure as error:
                errors[camera] = str(error)
            except OSError:
                errors[camera] = 'encoder_failed'
        encoded[agent_id] = replace(
            transition,
            frames=transition.frames if options.video == 'both' else {},
            mp4=mp4, playback_fps=options.playback_fps, video_errors=errors,
        )
    return encoded
