"""Read selected GGUF rows and replace one tensor in a new dense GGUF."""

from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import struct
import tempfile

import numpy as np


_METADATA_FORMAT = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
    7: "?", 10: "Q", 11: "q", 12: "d",
}
_LAYOUT = {0: (1, 4), 1: (1, 2), 12: (256, 144), 14: (256, 210)}
_READ_KEYS = {"general.architecture", "general.alignment", "qwen3.attention.layer_norm_rms_epsilon"}


def _unpack(stream, fmt):
    parser = struct.Struct("<" + fmt)
    return parser.unpack(stream.read(parser.size))


def _read_string(stream, *, keep=True):
    length, = _unpack(stream, "Q")
    if keep:
        return stream.read(length).decode("utf-8")
    stream.seek(length, os.SEEK_CUR)


def _metadata_value(stream, kind, keep=False):
    if kind == 8:
        return _read_string(stream, keep=keep)
    if kind == 9:
        item_kind, count = _unpack(stream, "IQ")
        if item_kind in _METADATA_FORMAT:
            stream.seek(count * struct.calcsize("<" + _METADATA_FORMAT[item_kind]), os.SEEK_CUR)
        else:
            for _ in range(count):
                _metadata_value(stream, item_kind)
        return None
    return _unpack(stream, _METADATA_FORMAT[kind])[0]


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    kind: int
    offset: int
    kind_position: int


def decode_weights(raw, kind):
    """Decode original Qwen3 F32/F16, Q4_K, or Q6_K tensor bytes."""
    if kind in (0, 1):
        return np.frombuffer(raw, dtype="<f4" if kind == 0 else "<f2").astype(np.float32)
    _, size = _LAYOUT[kind]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, size)
    if kind == 12:
        # Q4_K stores 8 groups of 32 weights, each with a packed scale and
        # minimum. The low and high nibbles give two successive groups.
        d, dmin = blocks[:, :4].copy().view("<f2").astype(np.float32).T
        lo_scale, lo_min, hi = np.hsplit(blocks[:, 4:16], 3)
        scale = np.concatenate((lo_scale & 63, (hi & 15) | ((lo_scale >> 2) & 48)), axis=1)
        minimum = np.concatenate((lo_min & 63, (hi >> 4) | ((lo_min >> 2) & 48)), axis=1)
        q = blocks[:, 16:].reshape(-1, 4, 32)
        levels = np.stack((q & 15, q >> 4), axis=2).reshape(-1, 8, 32)
        return ((d[:, None] * scale)[:, :, None] * levels
                - (dmin[:, None] * minimum)[:, :, None]).ravel()

    # Q6_K combines four low bits with two high bits and uses signed
    # scales for the resulting 16 groups of 16 weights.
    low = blocks[:, :128].reshape(-1, 4, 32)
    low = np.stack((low & 15, low >> 4), axis=2).reshape(-1, 8, 32)
    high = blocks[:, 128:192].reshape(-1, 2, 1, 32)
    high = ((high >> np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None]) & 3).reshape(-1, 8, 32)
    levels = ((low | (high << 4)).astype(np.int16) - 32).reshape(-1, 16, 16)
    scale = blocks[:, 192:208].view(np.int8)
    d = blocks[:, 208:210].copy().view("<f2").astype(np.float32)
    return ((d * scale)[:, :, None] * levels).ravel()


class GGUF:
    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.metadata = {}
        self.tensors = {}
        with self.path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"{path} is not a GGUF file.")
            version, tensors, fields = _unpack(stream, "IQQ")
            if version != 3:
                raise ValueError("This runner expects a little-endian GGUF v3 file.")
            for _ in range(fields):
                name = _read_string(stream)
                kind, = _unpack(stream, "I")
                value = _metadata_value(stream, kind, name in _READ_KEYS)
                if name in _READ_KEYS:
                    self.metadata[name] = value
            for _ in range(tensors):
                name = _read_string(stream)
                ndim, = _unpack(stream, "I")
                dims = _unpack(stream, "Q" * ndim)
                position = stream.tell()
                kind, offset = _unpack(stream, "IQ")
                self.tensors[name] = Tensor(dims[::-1], kind, offset, position)
            self.alignment = self.metadata.get("general.alignment", 32)
            self.data_start = self._align(stream.tell())

    def _align(self, position):
        return (position + self.alignment - 1) // self.alignment * self.alignment

    def rows(self, name, indices=None):
        tensor = self.tensors[name]
        rows, cols = (1, *tensor.shape) if len(tensor.shape) == 1 else tensor.shape
        unit, size = _LAYOUT[tensor.kind]
        if cols % unit:
            raise ValueError(f"Misaligned rows in {name}.")
        width = cols // unit * size
        start = self.data_start + tensor.offset
        with self.path.open("rb") as stream:
            if indices is None:
                stream.seek(start)
                return decode_weights(stream.read(rows * width), tensor.kind).reshape(rows, cols)
            result = np.empty((len(indices), cols), dtype=np.float32)
            for row, index in enumerate(indices):
                if not 0 <= index < rows:
                    raise ValueError("Calibration tokenizer produced an out-of-range token.")
                stream.seek(start + int(index) * width)
                result[row] = decode_weights(stream.read(width), tensor.kind)
            return result

    def write_fp16_tensor(self, name, values, output):
        tensor = self.tensors[name]
        if values.shape != tensor.shape or not np.isfinite(values).all():
            raise ValueError("Invalid replacement matrix.")
        values = np.asarray(values, dtype="<f2")
        if not np.isfinite(values).all():
            raise ValueError("Replacement would overflow FP16.")
        next_offset = min(
            (item.offset for item in self.tensors.values() if item.offset > tensor.offset),
            default=self.size - self.data_start,
        )
        new_size = self._align(values.nbytes)
        shift = new_size - (next_offset - tensor.offset)
        with self.path.open("rb") as source, tempfile.NamedTemporaryFile(
            dir=output.parent, delete=False, prefix=".sparsegpt-",
        ) as target:
            temporary = Path(target.name)
            try:
                header = bytearray(source.read(self.data_start))
                struct.pack_into("<I", header, tensor.kind_position, 1)  # GGML_TYPE_F16
                for item in self.tensors.values():
                    if item.offset >= next_offset:
                        struct.pack_into("<Q", header, item.kind_position + 4, item.offset + shift)
                target.write(header)
                # Copy the prefix and tail of the checkpoint in bounded chunks.
                remaining = tensor.offset
                while remaining:
                    data = source.read(min(remaining, 8 << 20))
                    if not data:
                        raise ValueError("The input checkpoint was truncated during export.")
                    target.write(data)
                    remaining -= len(data)
                values.tofile(target)
                target.write(bytes(new_size - values.nbytes))
                source.seek(self.data_start + next_offset)
                shutil.copyfileobj(source, target, 8 << 20)
                target.flush()
                os.link(temporary, output)  # Publish a complete file and preserve any existing result.
            finally:
                temporary.unlink()
