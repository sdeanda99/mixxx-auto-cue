"""Exact Mixxx BeatGrid-2.0 protobuf encoder and decoder.

Wire format (observed directly from Mixxx's ``library.beats`` column):
- Field 1 (tag 0x0A, length-delimited, len=9): Bpm message
  - Field 1 (tag 0x09, 64-bit little-endian IEEE 754 double): bpm
- Field 2 (tag 0x12, length-delimited, varint len): Beat message
  - Field 1 (tag 0x08, unsigned varint): first_beat_frame (in audio frames)
"""

from __future__ import annotations

import math
import struct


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
