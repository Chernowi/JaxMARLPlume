from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


_DTYPE_MAP = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U64": np.uint64,
    "U32": np.uint32,
    "U16": np.uint16,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def _read_header(blob: bytes) -> Tuple[dict, int]:
    if len(blob) < 8:
        raise ValueError("Invalid safetensors: file too small")
    header_len = struct.unpack("<Q", blob[:8])[0]
    header_start = 8
    header_end = header_start + int(header_len)
    if header_end > len(blob):
        raise ValueError("Invalid safetensors: header length out of range")
    header = json.loads(blob[header_start:header_end].decode("utf-8"))
    return header, header_end


def load_file(path: str | Path) -> Dict[str, np.ndarray]:
    """
    Minimal reader for `.safetensors` that returns CPU NumPy arrays.

    Supports common dtypes; raises on unsupported types (e.g. BF16).
    """
    p = Path(path)
    blob = p.read_bytes()
    header, data_start = _read_header(blob)

    out: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype_str = info["dtype"]
        if dtype_str not in _DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
        dtype = _DTYPE_MAP[dtype_str]
        shape = tuple(int(x) for x in info["shape"])
        off0, off1 = info["data_offsets"]
        start = data_start + int(off0)
        end = data_start + int(off1)
        view = memoryview(blob)[start:end]
        arr = np.frombuffer(view, dtype=dtype)
        out[name] = arr.reshape(shape)
    return out

