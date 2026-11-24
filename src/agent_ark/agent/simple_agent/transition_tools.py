"""Read selected camera frames from an immutable, already scoped record."""
from __future__ import annotations

from io import BytesIO
import json
import re

from .types import ImagePart, TextPart, ToolSpec


_RECORD = re.compile(r"transition-a[0-9]{6,19}-s[0-9]{6,19}\Z")
_FRAME = re.compile(r"camera-([0-9]{4,19})/([0-9]{4})\.png\Z")
_MAX_SHEET_FRAMES = 12
_TILE_WIDTH = 480
_TILE_HEIGHT = 360
TIMELINE_FILE = "timeline.json"


def realtime_timeline_file(cameras, timeline, history_truncated) -> bytes:
    """Serialize only public transport timing, with one entry per image."""
    if not isinstance(timeline, dict) or type(history_truncated) is not bool:
        raise ValueError("Invalid realtime transition timeline.")
    rows_by_camera = {}
    for camera, frames in cameras.items():
        if not frames:
            continue
        rows = timeline.get(camera)
        if not isinstance(rows, (list, tuple)) or len(rows) != len(frames):
            raise ValueError("Realtime timeline must match its camera frames.")
        previous_seq, previous_time, previous_tick = -1, 0.0, 0
        selected = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Invalid realtime timestamp.")
            seq = row.get("observation_seq")
            timestamp = row.get("simulation_time_seconds")
            tick = row.get("simulation_tick")
            if (type(seq) is not int or not previous_seq < seq < 2**63
                    or type(timestamp) not in (int, float) or not previous_time <= timestamp < 2**53
                    or type(tick) is not int or not previous_tick <= tick < 2**63):
                raise ValueError("Realtime timestamps must be chronological.")
            selected.append({"observation_seq": seq, "simulation_time_seconds": timestamp, "simulation_tick": tick})
            previous_seq, previous_time, previous_tick = seq, timestamp, tick
        rows_by_camera[camera] = selected
    return json.dumps({"kind": "realtime_window", "history_truncated": history_truncated,
                       "cameras": rows_by_camera}, separators=(",", ":")).encode("utf-8")


def transition_view_spec(*, realtime: bool = False) -> ToolSpec:
    index_number = {"type": "integer", "minimum": 1, "maximum": 1024}
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["record_id"],
        "properties": {
            "record_id": {"type": "string", "maxLength": 64,
                          "description": (
                              "Realtime observation window ID from the observation index."
                              if realtime else "Action transition record ID from the observation index.")},
            "camera_ids": {"type": "array", "items": {"type": "integer", "minimum": 0},
                           "description": "Select cameras in the supplied order. Omit for all cameras."},
            "indices": {"type": "array", "items": index_number,
                        "description": "Exact 1-based frame numbers for every selected camera."},
            "first": {**index_number, "description": "Inclusive start of a frame range."},
            "last": {**index_number, "description": "Inclusive end of a frame range."},
            "samples": {"type": "integer", "minimum": 1, "maximum": _MAX_SHEET_FRAMES,
                        "description": "Number of evenly spaced samples per camera within the range."},
            "format": {"type": "string", "enum": ["frames", "contact_sheet"],
                       "description": "Native individual images or one labeled chronological preview."},
        },
    }
    scope = ("Inspect earlier realtime camera samples. Each selected frame has a simulation timestamp. "
             "The simulation keeps running during the read; the tool submits no action. "
             if realtime else "Inspect an action's ordered process frames without advancing the environment. ")
    return ToolSpec("view_transition", scope +
                    "Use exact indices or sample a range across one or more cameras in one call. "
                    "The default contact_sheet previews up to 12 frames as one image. "
                    "Use format=frames for a few original-resolution images within the decision image budget. "
                    "Indices count captures within each camera, not simulator ticks.",
                    json.dumps(schema, ensure_ascii=False))


def transition_view_parts(record, args, *, remaining_images: int) -> tuple[TextPart | ImagePart, ...]:
    if record is None or not _RECORD.fullmatch(record.record_id):
        raise ValueError("Transition record is expired or unavailable in this tool scope.")
    cameras: dict[int, dict[int, tuple[str, bytes]]] = {}
    timeline = None
    for path, data in record.files:
        match = _FRAME.fullmatch(path)
        if match:
            camera, index = map(int, match.groups())
            cameras.setdefault(camera, {})[index] = (path, data)
        elif path == TIMELINE_FILE:
            timeline = json.loads(data)
    camera_ids = args.get("camera_ids", sorted(cameras))
    if (not camera_ids or len(camera_ids) > _MAX_SHEET_FRAMES
            or any(camera not in cameras for camera in camera_ids)
            or len(set(camera_ids)) != len(camera_ids)):
        raise ValueError("Select distinct camera IDs available in this transition.")
    end = min(max(cameras[camera]) for camera in camera_ids)
    form = args.get("format", "contact_sheet")
    budget = remaining_images if form == "frames" else _MAX_SHEET_FRAMES
    if remaining_images < 1:
        raise ValueError("The tool image budget for this decision is exhausted.")
    if "indices" in args:
        if any(key in args for key in ("first", "last", "samples")):
            raise ValueError("Use exact indices or a sampled range.")
        indices = args["indices"]
        if not indices or len(indices) > _MAX_SHEET_FRAMES or len(set(indices)) != len(indices):
            raise ValueError("Select a nonempty list of distinct frame indices.")
        indices = sorted(indices)
    else:
        first, last = args.get("first", 1), args.get("last", end)
        if not 1 <= first <= last <= end:
            raise ValueError("The range must lie inside every selected camera's frames.")
        per_camera = args.get("samples", max(1, min(4, budget // len(camera_ids))))
        count = min(per_camera, last - first + 1)
        indices = ([last] if count == 1 else
                   [first + offset * (last - first) // (count - 1) for offset in range(count)])
    if any(index not in cameras[camera] for camera in camera_ids for index in indices):
        raise ValueError("A selected index is unavailable in one or more cameras.")
    if len(indices) * len(camera_ids) > budget:
        message = ("Select fewer frames or use contact_sheet for the remaining image budget."
                   if form == "frames" else "Select at most 12 tiles for a contact sheet.")
        raise ValueError(message)
    entries = [(camera, index, *cameras[camera][index])
               for index in indices for camera in camera_ids]
    result = {
        "record_id": record.record_id, "record_digest": record.digest, "format": form,
        "available_by_camera": {camera: len(items) for camera, items in cameras.items()},
        "selected": [{"camera_id": camera, "frame": index,
                      "path": f"records/{record.record_id}/{path}"}
                     for camera, index, path, _ in entries],
    }
    timestamps = {}
    if timeline is not None:
        result.update(kind=timeline["kind"], history_truncated=timeline["history_truncated"])
        for row in result["selected"]:
            camera, index = row["camera_id"], row["frame"]
            frame_time = timeline["cameras"][str(camera)][index - 1]
            row.update(frame_time)
            timestamps[camera, index] = frame_time["simulation_time_seconds"]
    metadata = TextPart(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    if form == "frames":
        return (metadata, *(ImagePart(data, "image/png") for _, _, _, data in entries))
    return metadata, ImagePart(_contact_sheet(entries, min(4, len(camera_ids)), timestamps), "image/png")


def _contact_sheet(entries, columns: int, timestamps) -> bytes:
    from PIL import Image, ImageDraw

    label_height = 18
    rows = (len(entries) + columns - 1) // columns
    row_height = _TILE_HEIGHT + label_height
    sheet = Image.new("RGB", (columns * _TILE_WIDTH, rows * row_height), "#171a20")
    labels = ImageDraw.Draw(sheet)
    for slot, (camera, index, _, data) in enumerate(entries):
        x, y = (slot % columns) * _TILE_WIDTH, (slot // columns) * row_height
        with Image.open(BytesIO(data)) as source:
            if source.format != "PNG" or source.width * source.height > 16_000_000:
                raise ValueError("A process frame has an unsupported image size or format.")
            frame = source.convert("RGB")
        frame.thumbnail((_TILE_WIDTH, _TILE_HEIGHT), Image.Resampling.LANCZOS)
        sheet.paste(frame, (x + (_TILE_WIDTH - frame.width) // 2, y + label_height))
        label = f"Camera {camera}   Frame {index}"
        if (camera, index) in timestamps:
            label += f"   {timestamps[camera, index]:.3f} s"
        labels.text((x + 6, y + 3), label, fill="white")
    output = BytesIO()
    sheet.save(output, format="PNG", compress_level=3)
    return output.getvalue()
