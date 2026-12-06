#!/usr/bin/env node
// Node.js Bit-Exactness & Round-Trip Verification for MinBit v4 WASM-SIMD128.
//
// Usage:
//   node web/wasm/test_wasm_parity.mjs [path/to/minbit.mjs] [--native-bin ./build/minbit]

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
let wasmJsPath = path.resolve("docs/wasm/minbit.mjs");
let nativeBin = "";
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--native-bin" && i + 1 < args.length) {
    nativeBin = path.resolve(args[++i]);
  } else if (!args[i].startsWith("-")) {
    wasmJsPath = path.resolve(args[i]);
  }
}

const { default: createMinBit } = await import(pathToFileURL(wasmJsPath).href);
const M = await createMinBit();

const version = M.UTF8ToString(M._minbit_wasm_version());
const simd = M.UTF8ToString(M._minbit_wasm_simd());
const fmtVer = M._minbit_wasm_format_version();

console.log(`Loaded MinBit WASM: version=${version}, format=v${fmtVer}, simd=${simd}`);
if (simd !== "WASM-SIMD128") {
  throw new Error(`Expected WASM-SIMD128 backend, got ${simd}`);
}
if (fmtVer !== 4) {
  throw new Error(`Expected format v4, got v${fmtVer}`);
}

function sha256Hex(u8) {
  return crypto.createHash("sha256").update(u8).digest("hex");
}

function wasmCompress(inputU8, level = 0, autoTransform = true) {
  const inPtr = M._minbit_wasm_alloc(inputU8.length);
  if (!inPtr) throw new Error("wasm alloc failed");
  if (inputU8.length > 0) {
    M.HEAPU8.set(inputU8, inPtr);
  }
  const outPtr = M._minbit_wasm_compress(inPtr, inputU8.length, level, autoTransform ? 1 : 0);
  M._minbit_wasm_free(inPtr);
  if (!outPtr) {
    throw new Error(`wasm compress failed: ${M.UTF8ToString(M._minbit_wasm_last_error())}`);
  }
  const outLen = M._minbit_wasm_out_size();
  const transform = M.UTF8ToString(M._minbit_wasm_last_transform());
  const outCopy = M.HEAPU8.slice(outPtr, outPtr + outLen);
  M._minbit_wasm_free(outPtr);
  return { data: outCopy, transform };
}

function wasmDecompress(arcU8, maxOutputBytes = 64 * 1024 * 1024) {
  const inPtr = M._minbit_wasm_alloc(arcU8.length);
  if (!inPtr) throw new Error("wasm alloc failed");
  M.HEAPU8.set(arcU8, inPtr);
  const outPtr = M._minbit_wasm_decompress(inPtr, arcU8.length, maxOutputBytes);
  M._minbit_wasm_free(inPtr);
  if (!outPtr) {
    throw new Error(`wasm decompress failed: ${M.UTF8ToString(M._minbit_wasm_last_error())}`);
  }
  const outLen = M._minbit_wasm_out_size();
  const outCopy = M.HEAPU8.slice(outPtr, outPtr + outLen);
  M._minbit_wasm_free(outPtr);
  return outCopy;
}

// Deterministic test corpus covering WRT-lite text, structured JSON, binary, and empty streams
const prose = new TextEncoder().encode(
  Array.from(
    { length: 220 },
    (_, i) =>
      `Chapter ${i + 1}: The quick brown fox jumps over the lazy dog in London while Mr. Pickwick and the scientific community examined the compression algorithm.\n`
  ).join("")
);

const jsonLog = new TextEncoder().encode(
  JSON.stringify(
    Array.from({ length: 180 }, (_, i) => ({
      id: i,
      service: "minbit-v4-wasm",
      region: i % 2 === 0 ? "us-west-2" : "eu-central-1",
      ok: true,
      ratio: Number((0.18 + (i % 7) * 0.01).toFixed(3)),
    }))
  )
);

const syntheticBin = new Uint8Array(24576);
let s = 0x12345678;
for (let i = 0; i < syntheticBin.length; i++) {
  s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
  syntheticBin[i] = (i & 3) === 0 ? (i & 0xff) : ((s >>> 24) & 0x3f);
}

const cases = [
  { name: "empty", data: new Uint8Array(0), levels: [0, 2] },
  { name: "english_prose_wrt", data: prose, levels: [0, 1, 2] },
  { name: "structured_json", data: jsonLog, levels: [0, 2] },
  { name: "mixed_binary", data: syntheticBin, levels: [0, 2] },
];

const tmpDir = nativeBin ? fs.mkdtempSync(path.join(os.tmpdir(), "minbit-wasm-parity-")) : null;

try {
  for (const tc of cases) {
    for (const lvl of tc.levels) {
      const { data: arc, transform } = wasmCompress(tc.data, lvl, true);
      const restored = wasmDecompress(arc);
      if (sha256Hex(restored) !== sha256Hex(tc.data)) {
        throw new Error(`Round-trip SHA-256 mismatch for ${tc.name} L${lvl}`);
      }
      const wasmHash = sha256Hex(arc);

      if (nativeBin && tmpDir) {
        const rawPath = path.join(tmpDir, `${tc.name}.raw`);
        const natPath = path.join(tmpDir, `${tc.name}_L${lvl}.mbit`);
        const decPath = path.join(tmpDir, `${tc.name}_L${lvl}.dec`);
        fs.writeFileSync(rawPath, tc.data);
        execFileSync(nativeBin, ["c", `-${lvl}`, "-T1", "-q", rawPath, natPath]);
        const natArc = fs.readFileSync(natPath);
        const natHash = sha256Hex(natArc);
        if (natHash !== wasmHash) {
          throw new Error(
            `BIT-EXACTNESS FAILURE (${tc.name} L${lvl}): WASM=${wasmHash} vs Native=${natHash}`
          );
        }
        // Also verify native CLI decodes WASM-produced archive cleanly!
        const wasmArcPath = path.join(tmpDir, `${tc.name}_L${lvl}_wasm.mbit`);
        fs.writeFileSync(wasmArcPath, arc);
        execFileSync(nativeBin, ["d", "-q", wasmArcPath, decPath]);
        if (sha256Hex(fs.readFileSync(decPath)) !== sha256Hex(tc.data)) {
          throw new Error(`Native CLI decode of WASM archive failed for ${tc.name} L${lvl}`);
        }
      }

      console.log(
        `  [PASS] ${tc.name.padEnd(18)} L${lvl}: ${tc.data.length} -> ${arc.length} B ` +
          `(transform=${transform}, sha256=${wasmHash.slice(0, 16)}...)` +
          (nativeBin ? " == NATIVE BIT-EXACT!" : "")
      );
    }
  }

  // Corrupt stream rejection check in WASM (verifies C++ exception handling works!)
  const { data: sampleArc } = wasmCompress(prose, 0, true);
  sampleArc[sampleArc.length - 5] ^= 0xff;
  let rejected = false;
  try {
    wasmDecompress(sampleArc);
  } catch (err) {
    rejected = true;
    console.log(`  [PASS] Corrupt archive rejected cleanly in WASM: ${err.message}`);
  }
  if (!rejected) {
    throw new Error("WASM decoder failed to reject corrupted archive!");
  }

  console.log("ALL MINBIT v4 WASM-SIMD128 PARITY TESTS PASSED!");
} finally {
  if (tmpDir) {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
