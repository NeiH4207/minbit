// Dedicated Module Web Worker for MinBit v4 WebAssembly (SIMD128).
// Runs 100% locally in-browser without SharedArrayBuffer or COOP/COEP headers.

import createMinBit from "./wasm/minbit.mjs";

let modPromise = null;

function getModule() {
  if (!modPromise) {
    modPromise = createMinBit();
  }
  return modPromise;
}

async function sha256Hex(u8) {
  const hashBuf = await crypto.subtle.digest("SHA-256", u8);
  const bytes = new Uint8Array(hashBuf);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

async function gzipCompressBrowser(u8) {
  if (typeof CompressionStream === "undefined") {
    return null;
  }
  const t0 = performance.now();
  const cs = new CompressionStream("gzip");
  const writer = cs.writable.getWriter();
  const writePromise = writer.write(u8).then(() => writer.close());
  const chunks = [];
  const reader = cs.readable.getReader();
  let total = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  await writePromise;
  const elapsedMs = performance.now() - t0;
  return { size: total, elapsedMs };
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      const M = await getModule();
      self.postMessage({
        type: "ready",
        version: M.UTF8ToString(M._minbit_wasm_version()),
        formatVersion: M._minbit_wasm_format_version(),
        simd: M.UTF8ToString(M._minbit_wasm_simd()),
      });
      return;
    }

    if (msg.type === "compress") {
      const M = await getModule();
      const input = new Uint8Array(msg.buffer);
      const level = Number(msg.level ?? 0);
      const autoTransform = msg.autoTransform !== false;

      const origSha256 = await sha256Hex(input);
      const gzipRes = await gzipCompressBrowser(input);

      const inPtr = M._minbit_wasm_alloc(input.length);
      if (!inPtr) throw new Error("WASM memory allocation failed");
      if (input.length > 0) {
        M.HEAPU8.set(input, inPtr);
      }

      const t0 = performance.now();
      const outPtr = M._minbit_wasm_compress(inPtr, input.length, level, autoTransform ? 1 : 0);
      const elapsedMs = performance.now() - t0;
      M._minbit_wasm_free(inPtr);

      if (!outPtr) {
        const err = M.UTF8ToString(M._minbit_wasm_last_error()) || "Compression failed";
        throw new Error(err);
      }

      const outLen = M._minbit_wasm_out_size();
      const transform = M.UTF8ToString(M._minbit_wasm_last_transform());
      const blocks = M._minbit_wasm_last_blocks();
      const compressed = M.HEAPU8.slice(outPtr, outPtr + outLen);
      M._minbit_wasm_free(outPtr);

      const arcSha256 = await sha256Hex(compressed);
      self.postMessage(
        {
          type: "compressed",
          id: msg.id,
          origSize: input.length,
          origSha256,
          arcSha256,
          compSize: compressed.length,
          elapsedMs,
          transform,
          blocks,
          gzip: gzipRes,
          compressedBuffer: compressed.buffer,
        },
        [compressed.buffer]
      );
      return;
    }

    if (msg.type === "decompress") {
      const M = await getModule();
      const arc = new Uint8Array(msg.buffer);
      const maxOut = Number(msg.maxOutputBytes ?? 128 * 1024 * 1024);

      const inPtr = M._minbit_wasm_alloc(arc.length);
      if (!inPtr) throw new Error("WASM memory allocation failed");
      M.HEAPU8.set(arc, inPtr);

      const t0 = performance.now();
      const outPtr = M._minbit_wasm_decompress(inPtr, arc.length, maxOut);
      const elapsedMs = performance.now() - t0;
      M._minbit_wasm_free(inPtr);

      if (!outPtr) {
        const err = M.UTF8ToString(M._minbit_wasm_last_error()) || "Decompression failed";
        throw new Error(err);
      }

      const outLen = M._minbit_wasm_out_size();
      const blocks = M._minbit_wasm_last_blocks();
      const restored = M.HEAPU8.slice(outPtr, outPtr + outLen);
      M._minbit_wasm_free(outPtr);

      const restoredSha256 = await sha256Hex(restored);
      self.postMessage(
        {
          type: "decompressed",
          id: msg.id,
          restoredSize: restored.length,
          restoredSha256,
          elapsedMs,
          blocks,
          restoredBuffer: restored.buffer,
        },
        [restored.buffer]
      );
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg?.id ?? null,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
