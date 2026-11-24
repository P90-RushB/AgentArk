"""Opt-in, caller-owned observation products for one synchronous action step."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, Sequence

from PIL.Image import Image


_MAX_MP4_BYTES = 8 * 1024 * 1024
_MAX_ENCODE_PIXELS = 128 * 1024 * 1024
_MAX_FRAME_DIMENSION = 4096
_ENCODE_TIMEOUT_SECONDS = 15


class _EncodingFailure(Exception):
    pass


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


@dataclass(frozen=True)
class VideoStepResult:
    """The regular ArkEnv step result plus independently owned visuals."""

    obs: dict[int, dict]
    reward: dict[Any, Any]
    done: dict[Any, bool]
    info: dict[str, Any]
    transitions: dict[int, ActionTransition]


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


def _sample_frames(frames: tuple[bytes, ...], stride: int) -> tuple[bytes, ...]:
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
) -> dict[int, ActionTransition]:
    transitions = {}
    for agent_id, observation in observations.items():
        cameras = observation.get('vis') or []
        if not any(cameras):
            continue
        selected = options.camera_ids if options.camera_ids is not None else range(len(cameras))
        last = {camera: cameras[camera][-1].copy() for camera in selected if camera < len(cameras) and cameras[camera]}
        archive = archives.get(agent_id, {}).get('cameras', {})
        frames = {
            camera: _sample_frames(archive[camera], options.frame_stride)
            for camera in selected if camera in archive
        } if options.video != 'none' else {}
        transitions[agent_id] = ActionTransition(attempt, step, last, frames)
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
        encoded[agent_id] = ActionTransition(
            transition.attempt, transition.step, transition.last,
            transition.frames if options.video == 'both' else {}, mp4, options.playback_fps, errors,
        )
    return encoded
