"""Read selected camera frames from an immutable, already scoped record."""
from __future__ import annotations

from io import BytesIO
import json
import re

from PIL import Image, ImageDraw

from .types import ImagePart, TextPart, ToolSpec


_RECORD = re.compile(r"transition-a[0-9]{6,19}-s[0-9]{6,19}\Z")
_FRAME = re.compile(r"camera-([0-9]{4,19})/([0-9]{4})\.png\Z")
_MAX_SHEET_FRAMES = 12
_TILE_WIDTH = 480
_TILE_HEIGHT = 360


def transition_view_spec() -> ToolSpec:
    index_number = {"type": "integer", "minimum": 1, "maximum": 1024}
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["record_id"],
        "properties": {
            "record_id": {"type": "string", "maxLength": 64,
                          "description": "Action transition record ID from the observation index."},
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
    return ToolSpec("view_transition",
                    "Inspect an action's ordered process frames without advancing the environment. "
                    "Use exact indices or sample a range across one or more cameras in one call. "
                    "The default contact_sheet previews up to 12 frames as one image. "
                    "Use format=frames for a few original-resolution images within the decision image budget. "
                    "Indices count captures within each camera, not simulator ticks.",
                    json.dumps(schema, ensure_ascii=False))


def transition_view_parts(record, args, *, remaining_images: int) -> tuple[TextPart | ImagePart, ...]:
    if record is None or not _RECORD.fullmatch(record.record_id):
        raise ValueError("Transition record is expired or unavailable in this tool scope.")
    cameras: dict[int, dict[int, tuple[str, bytes]]] = {}
    for path, data in record.files:
        match = _FRAME.fullmatch(path)
        if match:
            camera, index = map(int, match.groups())
            cameras.setdefault(camera, {})[index] = (path, data)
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
    metadata = TextPart(json.dumps({
        "record_id": record.record_id, "record_digest": record.digest, "format": form,
        "available_by_camera": {camera: len(items) for camera, items in cameras.items()},
        "selected": [{"camera_id": camera, "frame": index,
                      "path": f"records/{record.record_id}/{path}"}
                     for camera, index, path, _ in entries],
    }, ensure_ascii=False, separators=(",", ":")))
    if form == "frames":
        return (metadata, *(ImagePart(data, "image/png") for _, _, _, data in entries))
    return metadata, ImagePart(_contact_sheet(entries, min(4, len(camera_ids))), "image/png")


def _contact_sheet(entries, columns: int) -> bytes:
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
        labels.text((x + 6, y + 3), f"Camera {camera}   Frame {index}", fill="white")
    output = BytesIO()
    sheet.save(output, format="PNG", compress_level=3)
    return output.getvalue()
