# minbit (Python Bindings)

Zero-dependency Python wrapper around the native C11 `libminbit` shared library (`.mbit` format v3).

## Quickstart

```python
import io
import minbit

# 1. In-memory buffer compression / decompression
raw = b"MinBit cross-platform minimum-bit compression! " * 1000
compressed = minbit.compress(raw, level=2, threads=0)
restored = minbit.decompress(compressed, max_output_bytes=10 * 1024 * 1024)
assert restored == raw

# 2. Bounded-RAM streaming file API
stats = minbit.compress_file("input.bin", "output.mbit", level=0, threads=0)
print(f"{stats.original_size} -> {stats.compressed_size} B ({stats.bits_per_byte:.3f} bpb)")
minbit.verify_file("output.mbit")
minbit.decompress_file("output.mbit", "restored.bin")

# 3. Streaming callback API for any Python binary file-like object
out = io.BytesIO()
minbit.compress_stream(io.BytesIO(raw), out, level=0, threads=0)
```

## Native Library Discovery

`minbit` locates `libminbit.dylib` / `libminbit.so` / `minbit.dll` automatically in:
1. `MINBIT_LIB_PATH` environment variable
2. Bundled `minbit/_lib/` directory
3. Local `build/` or `build/Release/` directory
4. System shared library paths
