"""Exact Mixxx BeatGrid-2.0 and BeatMap-1.0 protobuf encoders and decoders.

BeatGrid-2.0 wire format (observed directly from Mixxx's ``library.beats`` column):
- Field 1 (tag 0x0A, length-delimited, len=9): Bpm message
  - Field 1 (tag 0x09, 64-bit little-endian IEEE 754 double): bpm
- Field 2 (tag 0x12, length-delimited, varint len): Beat message
  - Field 1 (tag 0x08, unsigned varint): first_beat_frame (in audio frames)

BeatMap-1.0 wire format (from Mixxx 2.5 ``src/proto/beats.proto``):
- Repeated Field 1 (tag 0x0A, length-delimited, varint len): Beat message
  - Field 1 (tag 0x08, unsigned varint): frame_position (int32 audio frames)
  - Field 2 (optional bool, default=true): enabled
  - Field 3 (optional Source enum, default=ANALYZER): source
"""

from __future__ import annotations

import math
import numbers
import struct
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import numpy as np


def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError(f"varint value must be non-negative, got {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _decode_varint(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    pos = offset
    while pos < len(data):
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def encode_beatgrid_20(bpm: float, first_beat_frame: int) -> bytes:
    """Encode a constant BPM and first beat frame into a Mixxx BeatGrid-2.0 blob."""
    bpm_f = float(bpm)
    if not math.isfinite(bpm_f) or bpm_f <= 0.0:
        raise ValueError(f"bpm must be finite and positive, got {bpm!r}")

    frame = max(0, int(first_beat_frame))

    bpm_msg = b"\x09" + struct.pack("<d", bpm_f)
    beat_msg = b"\x08" + _encode_varint(frame)

    return b"\x0a" + _encode_varint(len(bpm_msg)) + bpm_msg + b"\x12" + _encode_varint(len(beat_msg)) + beat_msg


def decode_beatgrid_20(blob: bytes) -> tuple[float, int]:
    """Decode a Mixxx BeatGrid-2.0 blob into ``(bpm, first_beat_frame)``."""
    if not blob:
        raise ValueError("BeatGrid-2.0 blob is empty")

    data = bytes(blob)
    pos = 0
    bpm: float | None = None
    first_beat_frame: int | None = None

    while pos < len(data):
        tag, pos = _decode_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07

        if field_num == 1 and wire_type == 2:
            length, pos = _decode_varint(data, pos)
            end = pos + length
            if end > len(data):
                raise ValueError("truncated Bpm submessage")
            sub_pos = pos
            while sub_pos < end:
                sub_tag, sub_pos = _decode_varint(data, sub_pos)
                sub_field = sub_tag >> 3
                sub_wire = sub_tag & 0x07
                if sub_field == 1 and sub_wire == 1:
                    if sub_pos + 8 > end:
                        raise ValueError("truncated BPM double")
                    (bpm,) = struct.unpack_from("<d", data, sub_pos)
                    sub_pos += 8
                else:
                    raise ValueError(f"unexpected Bpm field={sub_field} wire={sub_wire}")
            pos = end
        elif field_num == 2 and wire_type == 2:
            length, pos = _decode_varint(data, pos)
            end = pos + length
            if end > len(data):
                raise ValueError("truncated Beat submessage")
            sub_pos = pos
            while sub_pos < end:
                sub_tag, sub_pos = _decode_varint(data, sub_pos)
                sub_field = sub_tag >> 3
                sub_wire = sub_tag & 0x07
                if sub_field == 1 and sub_wire == 0:
                    first_beat_frame, sub_pos = _decode_varint(data, sub_pos)
                else:
                    raise ValueError(f"unexpected Beat field={sub_field} wire={sub_wire}")
            pos = end
        else:
            raise ValueError(f"unexpected BeatGrid field={field_num} wire={wire_type}")

    if bpm is None or first_beat_frame is None:
        raise ValueError("BeatGrid-2.0 blob missing bpm or first_beat_frame")

    return bpm, first_beat_frame


def _skip_field(data: bytes, pos: int, wire_type: int, end: int) -> int:
    """Advance past an ignored protobuf field within ``[pos, end)``."""
    if wire_type == 0:
        _, pos = _decode_varint(data, pos)
        if pos > end:
            raise ValueError("truncated varint field in Beat submessage")
        return pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("truncated 64-bit field in Beat submessage")
        return pos + 8
    if wire_type == 2:
        length, pos = _decode_varint(data, pos)
        if pos + length > end:
            raise ValueError("truncated length-delimited field in Beat submessage")
        return pos + length
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("truncated 32-bit field in Beat submessage")
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type {wire_type}")


def encode_beatmap_10(beat_frames: Sequence[int] | np.ndarray) -> bytes:
    """Encode strictly increasing non-negative beat frames into a Mixxx BeatMap-1.0 blob."""
    if getattr(beat_frames, "ndim", 1) != 1:
        raise ValueError("beat_frames must be a 1D sequence")

    if len(beat_frames) < 2:
        raise ValueError(f"beat_frames must contain at least 2 beats, got {len(beat_frames)}")

    out = bytearray()
    prev: int | None = None
    for idx, raw in enumerate(beat_frames):
        if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
            raise ValueError(f"beat_frames[{idx}] must be an integer, got {raw!r}")
        frame = int(raw)
        if frame < 0:
            raise ValueError(f"beat_frames[{idx}] must be non-negative, got {frame}")
        if prev is not None and frame <= prev:
            raise ValueError(
                f"beat_frames must be strictly increasing (index {idx}: {frame} <= {prev})"
            )
        prev = frame

        beat_msg = b"\x08" + _encode_varint(frame)
        out.append(0x0A)
        out.extend(_encode_varint(len(beat_msg)))
        out.extend(beat_msg)

    return bytes(out)


def decode_beatmap_10(blob: bytes) -> list[int]:
    """Decode a Mixxx BeatMap-1.0 blob into a list of beat frame positions.

    Optional Beat fields such as ``enabled`` (field 2) and ``source`` (field 3)
    are cleanly ignored.
    """
    if not blob:
        raise ValueError("BeatMap-1.0 blob is empty")

    data = bytes(blob)
    pos = 0
    frames: list[int] = []

    while pos < len(data):
        tag, pos = _decode_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07

        if field_num == 1 and wire_type == 2:
            length, pos = _decode_varint(data, pos)
            end = pos + length
            if end > len(data):
                raise ValueError("truncated Beat submessage")
            sub_pos = pos
            frame_pos: int | None = None
            while sub_pos < end:
                sub_tag, sub_pos = _decode_varint(data, sub_pos)
                if sub_pos > end:
                    raise ValueError("truncated tag in Beat submessage")
                sub_field = sub_tag >> 3
                sub_wire = sub_tag & 0x07
                if sub_field == 1 and sub_wire == 0:
                    frame_pos, sub_pos = _decode_varint(data, sub_pos)
                    if sub_pos > end:
                        raise ValueError("truncated frame_position varint in Beat submessage")
                else:
                    sub_pos = _skip_field(data, sub_pos, sub_wire, end)
            if frame_pos is None:
                raise ValueError("Beat submessage missing frame_position")
            frames.append(frame_pos)
            pos = end
        else:
            raise ValueError(f"unexpected BeatMap field={field_num} wire={wire_type}")

    return frames
