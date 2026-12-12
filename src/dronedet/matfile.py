"""A small MAT5 parser for the hidden __function_workspace__ of MATLAB .mat files.

The dataset's labels are MATLAB Computer Vision Toolbox `groundTruth` objects.
scipy.io.loadmat cannot decode such class objects; it hands back their
serialized form as raw bytes in `__function_workspace__`. Those bytes are an
ordinary MAT5 element stream, so they can be parsed with the MAT-file format
specification: every element is (type, size, payload), and a miMATRIX element
holds array flags (which give the MATLAB class), dimensions, a name, then data.

Unlike a byte-size heuristic, this reads each array's real class and shape.
The idea of decoding the workspace in pure Python comes from the mcos-decoder
package (B. Ozdemir, MIT licence); this is an independent implementation.
"""

import struct
from dataclasses import dataclass, field

import numpy as np

MI_MATRIX = 14
MX_CELL, MX_STRUCT, MX_CHAR, MX_OPAQUE = 1, 2, 4, 17
NUMERIC_CLASSES = {6: np.float64, 7: np.float32, 8: np.int8, 9: np.uint8, 10: np.int16, 11: np.uint16,
                   12: np.int32, 13: np.uint32, 14: np.int64, 15: np.uint64}
DATA_TYPES = {1: "<i1", 2: "<u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8",
              16: "<u1"}


@dataclass
class MatArray:
    cls: int                    # MATLAB class id (6 = double, 1 = cell, ...)
    dims: tuple
    name: str
    data: np.ndarray = None     # numeric and char arrays
    cells: list = field(default_factory=list)   # cell arrays and struct fields

    @property
    def size(self):
        return int(np.prod(self.dims)) if self.dims else 0


def elements(buf, offset=0, end=None):
    """Yield (type, payload) for each element of a MAT5 element stream."""
    end = len(buf) if end is None else end
    while offset + 8 <= end:
        word = struct.unpack_from("<I", buf, offset)[0]
        if word >> 16:                                  # small data element: size in the upper 16 bits
            dtype, size = word & 0xFFFF, word >> 16
            yield dtype, buf[offset + 4: offset + 4 + size]
            offset += 8
            continue
        dtype, size = struct.unpack_from("<II", buf, offset)
        if dtype == 0 or offset + 8 + size > end:
            return
        yield dtype, buf[offset + 8: offset + 8 + size]
        offset += 8 + size + (-size % 8)


def parse_matrix(payload):
    """Decode one miMATRIX payload into a MatArray (recursively for cells and structs)."""
    parts = list(elements(payload))
    if len(parts) < 3:
        return MatArray(cls=0, dims=(), name="")
    flags = np.frombuffer(parts[0][1], "<u4")
    cls = int(flags[0] & 0xFF)
    if cls == MX_OPAQUE:
        # Class objects (MCOS): flags, name, object type, class name, then the serialized content.
        arr = MatArray(cls=cls, dims=(), name=parts[3][1].decode("latin-1") if len(parts) > 3 else "")
        arr.cells = [parse_matrix(p) for t, p in parts[1:] if t == MI_MATRIX]
        return arr
    dims = tuple(int(d) for d in np.frombuffer(parts[1][1], "<i4"))
    name = parts[2][1].decode("latin-1")
    arr = MatArray(cls=cls, dims=dims, name=name)
    rest = parts[3:]
    if cls == MX_CELL:
        arr.cells = [parse_matrix(p) for t, p in rest if t == MI_MATRIX]
    elif cls == MX_STRUCT and len(rest) >= 2:
        name_len = int(np.frombuffer(rest[0][1], "<i4")[0])
        raw = rest[1][1]
        arr.data = [raw[k:k + name_len].split(b"\0")[0].decode("latin-1") for k in range(0, len(raw), name_len)]
        arr.cells = [parse_matrix(p) for t, p in rest[2:] if t == MI_MATRIX]
    elif (cls in NUMERIC_CLASSES or cls == MX_CHAR) and rest:
        t, p = rest[0]
        values = np.frombuffer(p, DATA_TYPES.get(t, "<u1"))
        arr.data = values.astype(NUMERIC_CLASSES.get(cls, np.uint16)).reshape(dims, order="F") \
            if values.size == arr.size else values
    return arr


def parse_workspace(buf, preamble=8):
    """All top-level arrays in a __function_workspace__ byte string."""
    return [parse_matrix(p) for t, p in elements(buf, preamble) if t == MI_MATRIX]


def walk(arr, depth=0):
    """Depth-first (depth, array) pairs over a parsed tree."""
    yield depth, arr
    for c in arr.cells:
        yield from walk(c, depth + 1)
