#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B BF16 GGUF shards to standalone Tarkh PLE files.

Requires Python 3.9+, little endian Linux and g++ with OpenMP and _Float16.
Use OMP_NUM_THREADS to control parallelism. Existing files are never replaced.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from contextlib import ExitStack

ROWS = 1250028
SHARDS = 128
WIDTH = 128
ROW_BYTES = WIDTH * 2
PREFIX = "model.language_model.layers.1.ple.ple_embedding."


def gguf(f):
    def number(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return f.read(number("Q")).decode()

    def field(t):
        if t == 8:
            return string()
        if t == 9:
            kind, n = number("I"), number("Q")
            if n <= 128:
                return [field(kind) for _ in range(n)]
            # Skip tokenizer arrays without materializing the vocabulary.
            if kind == 8:
                for _ in range(n):
                    f.seek(number("Q"), 1)
            else:
                f.seek(n * struct.calcsize("<" + formats[kind]), 1)
            return None
        return number(formats[t])

    formats = "BbHhIif?xxQqd"
    if f.read(4) != b"GGUF" or number("I") != 3:
        raise ValueError("Expected GGUF v3")
    nt, nk = number("Q"), number("Q")
    meta = {string(): field(number("I")) for _ in range(nk)}
    tensors = {}
    for _ in range(nt):
        name = string()
        dims = [number("Q") for _ in range(number("I"))]
        tensors[name] = dims, number("I"), number("Q")
    align = meta.get("general.alignment", 32)
    return meta, tensors, (f.tell() + align - 1) // align * align


def locate(folder):
    meta = {}
    found = []
    for path in sorted(folder.glob("Qwen4-35B-A3B-BF16-*.gguf")):
        with path.open("rb") as f:
            info, tensors, start = gguf(f)
        meta.update(info)
        name = "per_layer_token_embd.weight"
        if name in tensors:
            shape, dtype, offset = tensors[name]
            if shape != [WIDTH, SHARDS * ROWS] or dtype != 30:
                raise ValueError("Expected BF16 PLE with 160003584 rows of 128 values")
            found.append((path, start + offset))
    if len(found) != 1 or meta.get("general.architecture") != "qwen4exp":
        raise ValueError("Expected one Qwen4 BF16 PLE tensor and the metadata shard")
    path, start = found[0]
    if path.stat().st_size < start + ROW_BYTES * ROWS * SHARDS:
        raise ValueError("Truncated BF16 tensor")
    constants = {}
    for key, name, n in [("layer_multipliers", "layer_multipliers", 3),
                         ("head_offsets", "ngram_heads_offsets", 16),
                         ("head_vocab_sizes", "ngram_heads_vocab_sizes", 16)]:
        values = meta["qwen4exp.ple." + key]
        if len(values) != n or any(v < 0 or v >= 2**53 for v in values):
            raise ValueError(key)
        constants[name] = values
    return path, start, constants


def encoder(tmp):
    lib = Path(tmp) / "encoder.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp",
                    "-fPIC", "-shared", str(Path(__file__).with_name("qwen4-ple.cpp")),
                    "-o", str(lib)], check=True)
    enc = ct.CDLL(str(lib))
    enc.train.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
    enc.train.restype = ct.c_float
    enc.encode.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
    enc.encode.restype = ct.c_int
    return enc


def header(bits, constants, unit, cb_size):
    offset = 0

    def span(size):
        nonlocal offset
        start = offset
        offset += (size + 63) // 64 * 64
        return dict(offset=start, nbytes=size)

    code = "tvq" + str(bits)
    tensors = {}
    for name, values in constants.items():
        tensors[PREFIX + name] = dict(kind="exact", dtype="I64", shape=[len(values)],
                                      data=span(len(values) * 8))
    for i in range(SHARDS):
        tensors[PREFIX + f"ngram_embedding.shard_{i}.weight"] = dict(
            kind="tvq", code=code, shape=[ROWS, WIDTH], unit=unit, rot_in=1, rot_out=1,
            packed=span(ROWS * WIDTH * bits // 8), codebook=span(cb_size),
            s_row=span(ROWS * 2), sign_in="", perm_in="")
    manifest = dict(format="tarkh", version=1, model_type="qwen4_ple_table", names={},
                    recipe=dict(code=code, shards=SHARDS, source="Qwen4-35B-A3B-BF16.gguf"),
                    tensors=tensors)
    payload = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode()
    payload += b" " * (-(len(payload) + 16) % 64)
    return b"TARKH001" + struct.pack("<Q", len(payload)) + payload


def write_part(f, data):
    f.write(data)
    f.write(bytes(-len(data) % 64))


def convert(src, start, constants, targets, enc, stack):
    # Deterministic sample from every shard for one shared codebook per format.
    sample = bytearray()
    for i in range(SHARDS):
        r = min((i * 138907 + 45273) % (ROWS - 64) // 4 * 4, ROWS - 96)
        src.seek(start + ROW_BYTES * (i * ROWS + r + 64))
        sample.extend(src.read(32 * ROW_BYTES))
    if len(sample) != SHARDS * 32 * ROW_BYTES:
        raise EOFError("Short read in training sample")
    sample = bytes(sample)
    files, books, buffers = {}, {}, {}
    for bits, target in targets.items():
        book = (ct.c_int8 * (128 if bits == 3 else 16))()
        unit = enc.train(bits, sample, len(sample) // ROW_BYTES, book)
        if not unit > 0:
            raise ValueError("Invalid training data")
        books[bits] = bytes(book)
        f = stack.enter_context(tempfile.NamedTemporaryFile(dir=target.parent))
        files[bits] = f
        f.write(header(bits, constants, unit, len(book)))
        for values in constants.values():
            write_part(f, struct.pack("<" + "q" * len(values), *values))
        buffers[bits] = (ct.create_string_buffer(ROWS * WIDTH * bits // 8),
                         ct.create_string_buffer(ROWS * 2))
    raw = ct.create_string_buffer(ROWS * ROW_BYTES)
    src.seek(start)
    for i in range(SHARDS):
        if src.readinto(raw) != len(raw):
            raise EOFError("Short read")
        if enc.encode(raw, ROWS, *buffers.get(3, (None, None)), *buffers.get(4, (None, None))):
            raise ValueError(f"Unrepresentable PLE values in shard {i}")
        for bits, f in files.items():
            packed, scales = buffers[bits]
            for part in (packed, books[bits], scales):
                write_part(f, part)
        print(f"{i + 1}/{SHARDS}", flush=True)
    for bits, f in files.items():
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, targets[bits])
        print(targets[bits], f.tell(), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with split BF16 GGUF")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, nargs="+", choices=(3, 4), default=[3, 4])
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("Little endian CPU required")
    targets = {b: args.output / f"qwen4_ple_tvq{b}.tarkh" for b in args.bits}
    for path in targets.values():
        if path.exists():
            parser.error(f"File exists: {path}")
    path, start, constants = locate(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as src, tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        convert(src, start, constants, targets, encoder(tmp), stack)


if __name__ == "__main__":
    main()
