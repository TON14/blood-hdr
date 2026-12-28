#!/usr/bin/env python3
"""Cross-language RGBE decode, thread-scaling, and WASM benchmarks for blood-hdr (blood-bench-v1)."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

import numpy as np

BENCH_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
CONFORMANCE_DIR = REPO_ROOT / "conformance"
ORACLE_DIR = CONFORMANCE_DIR / "hdr_oracle"
sys.path.insert(0, str(ORACLE_DIR))
sys.path.insert(0, str(CONFORMANCE_DIR))
import check_wasm_imports  # noqa: E402
import oracle  # noqa: E402
import run as conf_run  # noqa: E402

# Pinned upstream nothings/stb commit for reproducible C stb_image.h comparison.
STB_COMMIT = "21866938dc8288aec83f31bb02e655a0d3847cd7"
STB_URL = f"https://raw.githubusercontent.com/nothings/stb/{STB_COMMIT}/stb_image.h"
STB_SHA256 = "dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020"

RUST_IMAGE_VERSION = "0.25.6"

C_HARNESS_SRC = r"""
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_HDR
#include "stb_image.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t fnv_mix_u32(uint64_t h, uint32_t x) {
    const uint64_t p = 1099511628211ULL;
    h = (h ^ (uint64_t)(x & 0xFFu)) * p;
    h = (h ^ (uint64_t)((x >> 8) & 0xFFu)) * p;
    h = (h ^ (uint64_t)((x >> 16) & 0xFFu)) * p;
    h = (h ^ (uint64_t)((x >> 24) & 0xFFu)) * p;
    return h;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: stb_bench <in.hdr> <warmup> <batches> <iters>\n");
        return 2;
    }
    const char *path = argv[1];
    size_t warmup = (size_t)strtoull(argv[2], NULL, 10);
    size_t batches = (size_t)strtoull(argv[3], NULL, 10);
    size_t iters = (size_t)strtoull(argv[4], NULL, 10);
    if (batches < 1 || iters < 1) {
        fprintf(stderr, "batches and iters must be >= 1\n");
        return 2;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) { perror("fopen"); return 1; }
    if (fseek(fp, 0, SEEK_END) != 0) { perror("fseek"); fclose(fp); return 1; }
    long sz = ftell(fp);
    if (sz <= 0) { fprintf(stderr, "invalid file size\n"); fclose(fp); return 1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { perror("fseek"); fclose(fp); return 1; }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { perror("read"); fclose(fp); free(buf); return 1; }
    fclose(fp);

    int w = 0, h = 0, comp = 0;
    volatile uint32_t sink = 0;
    for (size_t i = 0; i < warmup; i++) {
        float *px = stbi_loadf_from_memory(buf, (int)sz, &w, &h, &comp, 3);
        if (!px) { fprintf(stderr, "stbi decode failed\n"); return 1; }
        uint32_t bits; memcpy(&bits, px, 4); sink = bits;
        stbi_image_free(px);
    }

    uint64_t *samples = (uint64_t *)malloc(batches * sizeof(uint64_t));
    for (size_t b = 0; b < batches; b++) {
        uint64_t t0 = now_ns();
        for (size_t i = 0; i < iters; i++) {
            float *px = stbi_loadf_from_memory(buf, (int)sz, &w, &h, &comp, 3);
            if (!px) { fprintf(stderr, "stbi decode failed\n"); return 1; }
            uint32_t bits; memcpy(&bits, px, 4); sink = bits;
            stbi_image_free(px);
        }
        uint64_t t1 = now_ns();
        samples[b] = (t1 - t0) / iters;
    }

    float *px = stbi_loadf_from_memory(buf, (int)sz, &w, &h, &comp, 3);
    if (!px) { fprintf(stderr, "stbi decode failed\n"); return 1; }
    size_t n = (size_t)w * (size_t)h * 3;
    if (argc >= 6) {
        FILE *df = fopen(argv[5], "wb");
        if (!df || fwrite(px, sizeof(float), n, df) != n) { perror("dump"); return 1; }
        fclose(df);
    }
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits; memcpy(&bits, &px[i], 4);
        hash = fnv_mix_u32(hash, bits);
    }
    stbi_image_free(px);
    free(buf);

    qsort(samples, batches, sizeof(uint64_t), cmp_u64);
    uint64_t med = samples[batches / 2];
    uint64_t p95 = samples[((batches - 1) * 95) / 100];
    free(samples);

    printf("{\"mode\":\"decode\",\"width\":%d,\"height\":%d,\"input_bytes\":%ld,\"median_ns\":%llu,\"p95_ns\":%llu,\"hash_hex\":\"%016llx\"}\n",
           w, h, sz, (unsigned long long)med, (unsigned long long)p95, (unsigned long long)hash);
    (void)sink;
    return 0;
}
"""

RUST_CARGO_TOML = f"""[package]
name = "hdr_rust_bench"
version = "0.1.0"
edition = "2021"

[dependencies]
image = {{ version = "{RUST_IMAGE_VERSION}", default-features = false, features = ["hdr"] }}

[profile.release]
opt-level = 3
"""

RUST_MAIN_RS = r"""
use image::codecs::hdr::HdrDecoder;
use image::ImageDecoder;
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::time::Instant;

fn fnv_mix_u32(mut h: u64, x: u32) -> u64 {
    const P: u64 = 1099511628211;
    h = (h ^ (x & 0xFF) as u64).wrapping_mul(P);
    h = (h ^ ((x >> 8) & 0xFF) as u64).wrapping_mul(P);
    h = (h ^ ((x >> 16) & 0xFF) as u64).wrapping_mul(P);
    h = (h ^ ((x >> 24) & 0xFF) as u64).wrapping_mul(P);
    h
}

fn decode_once(data: &[u8]) -> (u32, u32, Vec<u8>) {
    let dec = HdrDecoder::new(Cursor::new(data)).expect("hdr header");
    let (w, h) = dec.dimensions();
    let total = dec.total_bytes() as usize;
    let mut bytes = vec![0u8; total];
    dec.read_image(&mut bytes).expect("hdr decode");
    (w, h, bytes)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: hdr_rust_bench <in.hdr> <warmup> <batches> <iters>");
        std::process::exit(2);
    }
    let data = fs::read(&args[1]).expect("read");
    let warmup: usize = args[2].parse().unwrap();
    let batches: usize = args[3].parse().unwrap();
    let iters: usize = args[4].parse().unwrap();
    if batches < 1 || iters < 1 {
        eprintln!("batches and iters must be >= 1");
        std::process::exit(2);
    }

    for _ in 0..warmup {
        let (_, _, bytes) = decode_once(black_box(&data));
        black_box(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    }

    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..iters {
            let (_, _, bytes) = decode_once(black_box(&data));
            black_box(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        samples.push((t0.elapsed().as_nanos() / iters as u128) as u64);
    }
    let (w, h, bytes) = decode_once(&data);
    let mut hash: u64 = 14695981039346656037;
    for ch in bytes.chunks_exact(4) {
        let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]);
        hash = fnv_mix_u32(hash, v.to_bits());
    }
    samples.sort_unstable();
    let med = samples[batches / 2];
    let p95 = samples[((batches - 1) * 95) / 100];
    println!(
        "{{\"mode\":\"decode\",\"width\":{},\"height\":{},\"input_bytes\":{},\"median_ns\":{},\"p95_ns\":{},\"hash_hex\":\"{:016x}\"}}",
        w, h, data.len(), med, p95, hash
    );
}
"""

NODE_WASM_BENCH_JS = r"""
const fs = require("node:fs");
const wasmBytes = fs.readFileSync(process.argv[2]);
const hdrBytes = fs.readFileSync(process.argv[3]);
const warmup = Number(process.argv[4]);
const batches = Number(process.argv[5]);
const iters = Number(process.argv[6]);

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const e = instance.exports;
  if (typeof e.__wasm_call_ctors === "function") e.__wasm_call_ctors();
  const ptr = e.blood_alloc(hdrBytes.length, 16) >>> 0;
  if (ptr === 0) throw new Error("blood_alloc returned 0");
  new Uint8Array(e.memory.buffer, ptr, hdrBytes.length).set(hdrBytes);

  let last = 0;
  for (let i = 0; i < warmup; i++) {
    last = e.hdr_decode_bench(ptr, hdrBytes.length);
    if (last < 0) throw new Error(`hdr_decode_bench failed during warmup: ${last}`);
  }
  const samples = [];
  for (let b = 0; b < batches; b++) {
    const t0 = process.hrtime.bigint();
    for (let i = 0; i < iters; i++) {
      last = e.hdr_decode_bench(ptr, hdrBytes.length);
      if (last < 0) throw new Error(`hdr_decode_bench failed during timing: ${last}`);
    }
    const t1 = process.hrtime.bigint();
    samples.push(Number((t1 - t0) / BigInt(iters)));
  }
  const parProbe = e.hdr_par_probe(ptr, hdrBytes.length);
  e.blood_free(ptr, hdrBytes.length);
  if (parProbe !== 2) throw new Error(`hdr_par_probe returned ${parProbe}, expected 2`);
  samples.sort((a, b) => a - b);
  const med = samples[Math.floor(samples.length / 2)];
  const p95 = samples[Math.floor(((samples.length - 1) * 95) / 100)];
  console.log(JSON.stringify({
    median_ns: med,
    p95_ns: p95,
    input_bytes: hdrBytes.length,
    probe_ret: last,
    par_probe_ret: parProbe,
  }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def _gnu_time_path() -> str | None:
    time_bin = shutil.which("/usr/bin/time")
    if not time_bin:
        return None
    try:
        probe = subprocess.run([time_bin, "--version"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    combined = (probe.stdout or "") + (probe.stderr or "")
    return time_bin if probe.returncode == 0 and "GNU" in combined else None


_GNU_TIME = _gnu_time_path()

_RSS_WRAPPER = (
    "import pathlib, resource, subprocess, sys; "
    "rss_out = pathlib.Path(sys.argv[1]); "
    "p = subprocess.run(sys.argv[2:]); "
    "ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss; "
    "rss_kb = ru // 1024 if sys.platform == 'darwin' else ru; "
    "rss_out.write_text(str(int(rss_kb)), encoding='utf-8'); "
    "sys.exit(p.returncode)"
)


def run_with_rss(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[str, int]:
    """Run subprocess safely (no pipe deadlock, enforced timeout) and return (stdout_text, peak_rss_kb)."""
    with tempfile.NamedTemporaryFile(suffix=".rss", delete=False) as tf:
        rss_file = pathlib.Path(tf.name)
    try:
        if _GNU_TIME:
            wrapped = [_GNU_TIME, "-f", "%M", "-o", str(rss_file), *cmd]
        else:
            wrapped = [sys.executable, "-c", _RSS_WRAPPER, str(rss_file), *cmd]
        proc = subprocess.run(wrapped, capture_output=True, text=True, env=env, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
        raw_rss = rss_file.read_text(encoding="utf-8").strip().splitlines() if rss_file.is_file() else []
        rss_kb = int(raw_rss[-1]) if raw_rss else 0
        return proc.stdout, rss_kb
    finally:
        rss_file.unlink(missing_ok=True)


def generate_workload_hdr(path: pathlib.Path, w: int, h: int) -> dict:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.05 + 2.5 * u
    rgb[:, :, 1] = 0.08 + 1.8 * (1.0 - v)
    rgb[:, :, 2] = 0.25 + 4.0 * ((1.0 - v) ** 2)
    sun = np.exp(-((u - 0.3) ** 2 + (v - 0.25) ** 2) / 0.002) * 120.0
    rgb[:, :, 0] += sun * 1.0
    rgb[:, :, 1] += sun * 0.92
    rgb[:, :, 2] += sun * 0.75
    oracle.write_rgbe_raw(path, rgb, rle=True)
    return {"width": w, "height": h, "input_bytes": path.stat().st_size, "raw_rgb_f32_bytes": w * h * 3 * 4}


def build_blood_harness(work_dir: pathlib.Path, blood_bin: str) -> pathlib.Path:
    ws_dir = work_dir / "blood_bench_ws"
    hdr_dir = ws_dir / "hdr"
    harness_dir = ws_dir / "harness"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    conf_run.stage_hdr_sources(REPO_ROOT, hdr_dir, exclude_dirs={work_dir.resolve(), ws_dir.resolve()})
    lock_file = REPO_ROOT / "package.lock"
    if lock_file.is_file():
        shutil.copy2(lock_file, ws_dir / "package.lock")
    shutil.copytree(BENCH_DIR / "harness", harness_dir)
    (ws_dir / "workspace.blood").write_text('Workspace {\n    members: ["hdr", "harness"]\n}\n', encoding="utf-8")
    subprocess.run([blood_bin, "pkg", "fetch"], cwd=ws_dir, check=True, capture_output=True, text=True, timeout=120)
    out_bin = work_dir / "hdr_bench_harness"
    subprocess.run([blood_bin, "build", "hdr_bench_harness.main", "--release", "-o", str(out_bin)], cwd=ws_dir, check=True, capture_output=True, text=True, timeout=300)
    return out_bin


def build_wasm_pair(work_dir: pathlib.Path, blood_bin: str) -> tuple[pathlib.Path, pathlib.Path]:
    # 1. Size / 0-import smoke wasm (matches CI).
    ws_smoke = work_dir / "wasm_smoke_ws"
    if ws_smoke.exists():
        shutil.rmtree(ws_smoke)
    conf_run.stage_hdr_sources(REPO_ROOT, ws_smoke / "hdr", exclude_dirs={work_dir.resolve(), ws_smoke.resolve()})
    if (REPO_ROOT / "package.lock").is_file():
        shutil.copy2(REPO_ROOT / "package.lock", ws_smoke / "package.lock")
    shutil.copytree(CONFORMANCE_DIR / "wasm_smoke", ws_smoke / "wasm_smoke")
    (ws_smoke / "workspace.blood").write_text('Workspace {\n    members: ["hdr", "wasm_smoke"]\n}\n', encoding="utf-8")
    subprocess.run([blood_bin, "pkg", "fetch"], cwd=ws_smoke, check=True, capture_output=True, text=True, timeout=120)
    smoke_wasm = work_dir / "hdr_smoke.wasm"
    subprocess.run(
        [blood_bin, "build", "hdr_wasm_smoke", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "--release", "--opt", "z", "-o", str(smoke_wasm)],
        cwd=ws_smoke,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )

    # 2. Warm V8 decode + par_for_chunks_mut 0-import probe wasm.
    ws_probe = work_dir / "wasm_probe_ws"
    if ws_probe.exists():
        shutil.rmtree(ws_probe)
    conf_run.stage_hdr_sources(REPO_ROOT, ws_probe / "hdr", exclude_dirs={work_dir.resolve(), ws_probe.resolve()})
    if (REPO_ROOT / "package.lock").is_file():
        shutil.copy2(REPO_ROOT / "package.lock", ws_probe / "package.lock")
    shutil.copytree(BENCH_DIR / "wasm_probe", ws_probe / "wasm_probe")
    (ws_probe / "workspace.blood").write_text('Workspace {\n    members: ["hdr", "wasm_probe"]\n}\n', encoding="utf-8")
    subprocess.run([blood_bin, "pkg", "fetch"], cwd=ws_probe, check=True, capture_output=True, text=True, timeout=120)
    probe_wasm = work_dir / "hdr_bench_probe.wasm"
    res = subprocess.run(
        [blood_bin, "build", "hdr_wasm_bench", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "--release", "--opt", "3", "-o", str(probe_wasm)],
        cwd=ws_probe,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"wasm probe build failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    return smoke_wasm, probe_wasm


def fetch_and_build_stb(work_dir: pathlib.Path, stb_header: pathlib.Path | None) -> pathlib.Path | dict:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return {"status": "skipped", "reason": "no C compiler found"}
    hdr_path = work_dir / "stb_image.h"
    if stb_header is not None:
        if not stb_header.is_file():
            return {"status": "failed", "reason": f"--stb-header not found: {stb_header}"}
        data = stb_header.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != STB_SHA256:
            return {"status": "failed", "reason": f"--stb-header sha256 mismatch: {digest} != {STB_SHA256}"}
        hdr_path.write_bytes(data)
    else:
        try:
            data = urllib.request.urlopen(STB_URL, timeout=20).read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"status": "skipped_offline", "reason": f"failed to fetch stb_image.h: {exc}"}
        digest = hashlib.sha256(data).hexdigest()
        if digest != STB_SHA256:
            return {"status": "failed", "reason": f"stb_image.h sha256 mismatch: {digest} != {STB_SHA256}"}
        hdr_path.write_bytes(data)
    src = work_dir / "stb_bench.c"
    src.write_text(C_HARNESS_SRC, encoding="utf-8")
    out_bin = work_dir / "stb_bench"
    is_x86_64 = platform.machine() in ("x86_64", "AMD64")
    c_flags = [cc, "-O3", *(["-march=x86-64-v3"] if is_x86_64 else []), "-DNDEBUG", str(src), "-o", str(out_bin), "-lm"]
    subprocess.run(c_flags, check=True, capture_output=True, text=True, timeout=120)
    return out_bin


_CARGO_FATAL_FAILURE_MARKERS = (
    "error[e",
    "could not compile",
    "failed to run custom build command",
    "permission denied",
    "no space left on device",
)

_CARGO_OFFLINE_MARKERS = (
    "--offline was specified",
    "failed to download",
    "could not resolve host",
    "failed to resolve host",
    "network is unreachable",
    "connection refused",
    "name or service not known",
    "dns error",
    "failed to connect",
    "cannot download",
)


def classify_cargo_error(stderr_text: str) -> str:
    fatal_lines = [
        line.lstrip().lower()
        for line in stderr_text.splitlines()
        if line.lstrip().lower().startswith(("error:", "error[e", "caused by:"))
    ]
    if not fatal_lines:
        return "failed"
    if any(m in line for line in fatal_lines for m in _CARGO_FATAL_FAILURE_MARKERS):
        return "failed"
    return "skipped_offline" if any(m in line for line in fatal_lines for m in _CARGO_OFFLINE_MARKERS) else "failed"


def build_rust_rivals(work_dir: pathlib.Path) -> tuple[pathlib.Path | dict, pathlib.Path | dict]:
    cargo = shutil.which("cargo")
    if not cargo:
        skip = {"status": "skipped", "reason": "cargo not found"}
        return skip, skip
    crate_dir = work_dir / "rust_bench"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(RUST_CARGO_TOML, encoding="utf-8")
    (crate_dir / "src" / "main.rs").write_text(RUST_MAIN_RS, encoding="utf-8")

    is_x86_64 = platform.machine() in ("x86_64", "AMD64")
    cpu_flag = " -C target-cpu=x86-64-v3" if is_x86_64 else ""
    results: list[pathlib.Path | dict] = []
    for label, rustflags, target_dir in [
        ("release", cpu_flag.strip(), crate_dir / "target_rel"),
        ("release_overflow_checks", f"-C overflow-checks=yes{cpu_flag}", crate_dir / "target_ovf"),
    ]:
        env = os.environ.copy()
        env["RUSTFLAGS"] = rustflags
        env["CARGO_TARGET_DIR"] = str(target_dir)
        proc = subprocess.run([cargo, "build", "--release"], cwd=crate_dir, env=env, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            err_tail = ((proc.stderr or "").strip() or (proc.stdout or "").strip())[-400:]
            status = classify_cargo_error(proc.stderr or "")
            results.append({"status": status, "profile": label, "reason": err_tail})
        else:
            results.append(target_dir / "release" / "hdr_rust_bench")
    return results[0], results[1]


def mb_per_s(n_bytes: int, ns: int) -> float:
    return (float(n_bytes) / (1024.0 * 1024.0)) / (float(ns) / 1e9) if ns > 0 else 0.0


def format_summary(report: dict) -> str:
    dec = report["rgbe_decode"]
    lines = [
        "## blood-hdr Benchmarks (`blood-bench-v1`)",
        "",
        f"- **Commit:** `{report['commit']}`",
        f"- **Blood:** `{report['blood_version']}`",
        f"- **Host:** `{report['host']['cpu_model']}` ({report['host']['logical_cpus']} logical CPUs, `{report['host']['platform']}`)",
        "",
        f"### RGBE Decode ({dec['workload']['width']}x{dec['workload']['height']}, {dec['workload']['input_bytes']} B RLE `.hdr`, warm in-process)",
        "",
        "| Implementation | median ns/iter | p95 ns/iter | MB/s (input) | peak RSS KiB | Hash parity | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for name, entry in dec["results"].items():
        if entry["status"] != "ok":
            lines.append(f"| `{name}` | - | - | - | - | - | {entry['status']}: {entry.get('reason', '')[:80]} |")
            continue
        lines.append(
            f"| `{name}` | {entry['median_ns']} | {entry['p95_ns']} | {entry['input_mb_s']:.1f} | {entry['peak_rss_kb']} | {entry.get('hash_parity', '-')} | ok |"
        )
    lines.extend(["", "### Thread Scaling (`PoolTasks`)", "", "| Workload | Threads | median ns/iter | Speedup vs 1T | MB/s (out) | peak RSS KiB | Hash parity |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"])
    for wl_name, wl in report["thread_scaling"].items():
        base_ns = wl["runs"][0]["median_ns"]
        for r in wl["runs"]:
            sp = float(base_ns) / float(r["median_ns"]) if r["median_ns"] > 0 else 0.0
            lines.append(
                f"| `{wl_name}` | {r['threads']} | {r['median_ns']} | {sp:.2f}x | {r['output_mb_s']:.1f} | {r['peak_rss_kb']} | {r['hash_parity']} |"
            )
    w = report["wasm"]
    lines.extend(
        [
            "",
            "### WebAssembly (`wasm32-unknown-unknown`)",
            "",
            f"- `hdr_smoke.wasm` (`--opt z`): **{w['smoke']['raw_bytes']} B** raw, **{w['smoke']['gzip9_bytes']} B** gzip-9, **{w['smoke']['imports']}** imports (`hdr_smoke_probe`).",
            f"- `hdr_bench_probe.wasm` (`--opt 3`): **{w['probe']['raw_bytes']} B** raw, **{w['probe']['gzip9_bytes']} B** gzip-9, **{w['probe']['imports']}** imports (`hdr_decode_bench`, `hdr_par_probe`).",
        ]
    )
    v8 = w.get("v8_decode", {})
    if v8.get("status") == "ok":
        lines.append(
            f"- Warm Node.js/V8 WASM decode: **{v8['median_ns']} ns/iter** (p95 {v8['p95_ns']} ns), **{v8['input_mb_s']:.1f} MB/s** input (`par_probe_ret={v8['par_probe_ret']}`)."
        )
    elif v8:
        detail = v8.get("reason") or f"probe_ret={v8.get('probe_ret')}, par_probe_ret={v8.get('par_probe_ret')}"
        lines.append(f"- Warm Node.js/V8 WASM decode: **{v8.get('status', 'unknown')}** ({detail}).")
    return "\n".join(lines) + "\n"


def execute(args: argparse.Namespace, work_dir: pathlib.Path) -> int:
    blood_bin = shutil.which(args.blood) or args.blood
    blood_ver = conf_run.capture_version([blood_bin, "--version"])
    commit = conf_run.capture_commit(REPO_ROOT)

    hdr_path = work_dir / "bench_1024x512.hdr"
    workload = generate_workload_hdr(hdr_path, args.width, args.height)
    print(f"Workload: {args.width}x{args.height} RLE .hdr ({workload['input_bytes']} bytes)")

    print("Building Blood benchmark harness...")
    blood_harness = build_blood_harness(work_dir, blood_bin)
    print("Building WASM smoke & V8 probe binaries...")
    smoke_wasm, probe_wasm = build_wasm_pair(work_dir, blood_bin)

    # Check 0 imports on BOTH smoke and par probe wasm binaries.
    s_imp, s_raw, s_gz, s_names, s_miss = check_wasm_imports.check_wasm(smoke_wasm, ["hdr_smoke_probe"])
    p_imp, p_raw, p_gz, p_names, p_miss = check_wasm_imports.check_wasm(probe_wasm, ["hdr_decode_bench", "hdr_par_probe"])
    if s_imp != 0 or s_miss or p_imp != 0 or p_miss:
        raise RuntimeError(f"WASM import/export check failed: smoke=({s_imp},{s_names},{s_miss}) probe=({p_imp},{p_names},{p_miss})")
    print(f"WASM smoke: 0 imports, raw={s_raw} B, gzip-9={s_gz} B")
    print(f"WASM probe (incl. *_par): 0 imports, raw={p_raw} B, gzip-9={p_gz} B")

    # Decode benchmark: Blood vs C stb_image.h vs Rust image crate
    decode_results: dict[str, dict] = {}
    blood_dump = work_dir / "blood_decode.f32"
    stb_dump = work_dir / "stb_decode.f32"
    out_b, rss_b = run_with_rss([str(blood_harness), "decode", str(hdr_path), "5", "10", "20", str(blood_dump)])
    bd = json.loads(out_b.strip().splitlines()[-1])
    ref_hash = bd["hash_hex"]
    blood_px = np.fromfile(blood_dump, dtype="<f4")
    decode_results["blood_hdr_release"] = {
        "status": "ok",
        "median_ns": bd["median_ns"],
        "p95_ns": bd["p95_ns"],
        "input_mb_s": mb_per_s(workload["input_bytes"], bd["median_ns"]),
        "peak_rss_kb": rss_b,
        "hash_hex": ref_hash,
        "hash_parity": "reference",
    }
    print(f"  blood_hdr_release:           {bd['median_ns']:>10d} ns/iter  {decode_results['blood_hdr_release']['input_mb_s']:6.1f} MB/s  rss={rss_b} KiB  hash={ref_hash}")

    stb = fetch_and_build_stb(work_dir, args.stb_header)
    if isinstance(stb, dict):
        decode_results["c_stb_image_O3"] = stb
        print(f"  c_stb_image_O3:              {stb['status']} ({stb.get('reason', '')})")
    else:
        out_c, rss_c = run_with_rss([str(stb), str(hdr_path), "5", "10", "20", str(stb_dump)])
        cd = json.loads(out_c.strip().splitlines()[-1])
        stb_px = np.fromfile(stb_dump, dtype="<f4")
        if cd["hash_hex"] == ref_hash:
            parity = "exact"
            max_abs = 0.0
            max_rel = 0.0
        elif stb_px.shape == blood_px.shape and np.isfinite(stb_px).all():
            diff = np.abs(stb_px.astype(np.float64) - blood_px.astype(np.float64))
            max_abs = float(diff.max())
            # stb_image.h applies Greg Ward's (c + 0.5) * scale midpoint convention:
            # per-pixel error is bounded by 0.5 * scale <= (0.5 / 128) * max(r, g, b) < 0.004.
            px_max = np.maximum(blood_px.reshape(-1, 3).max(axis=1, keepdims=True).astype(np.float64), 1e-3)
            max_rel = float((diff.reshape(-1, 3) / px_max).max())
            parity = "numeric_midpoint_0.5" if max_rel <= 0.0045 else f"mismatch(max_rel_maxc={max_rel:.3e})"
        else:
            max_abs = float("nan")
            max_rel = float("nan")
            parity = f"mismatch({cd['hash_hex']})"
        decode_results["c_stb_image_O3"] = {
            "status": "ok",
            "median_ns": cd["median_ns"],
            "p95_ns": cd["p95_ns"],
            "input_mb_s": mb_per_s(workload["input_bytes"], cd["median_ns"]),
            "peak_rss_kb": rss_c,
            "hash_hex": cd["hash_hex"],
            "hash_parity": parity,
            "max_abs_vs_blood": max_abs if np.isfinite(max_abs) else None,
            "max_rel_vs_pixel_maxc": max_rel if np.isfinite(max_rel) else None,
        }
        print(f"  c_stb_image_O3:              {cd['median_ns']:>10d} ns/iter  {decode_results['c_stb_image_O3']['input_mb_s']:6.1f} MB/s  rss={rss_c} KiB  parity={parity} (max_abs={max_abs:.2e}, max_rel_maxc={max_rel:.2e})")

    rust_rel, rust_ovf = build_rust_rivals(work_dir)
    for key, obj in [("rust_image_release", rust_rel), ("rust_image_overflow_checks", rust_ovf)]:
        if isinstance(obj, dict):
            decode_results[key] = obj
            print(f"  {key:28s} {obj['status']} ({obj.get('reason', '')[:120]})")
        else:
            out_r, rss_r = run_with_rss([str(obj), str(hdr_path), "5", "10", "20"])
            rd = json.loads(out_r.strip().splitlines()[-1])
            parity = "exact" if rd["hash_hex"] == ref_hash else f"mismatch({rd['hash_hex']})"
            decode_results[key] = {
                "status": "ok",
                "median_ns": rd["median_ns"],
                "p95_ns": rd["p95_ns"],
                "input_mb_s": mb_per_s(workload["input_bytes"], rd["median_ns"]),
                "peak_rss_kb": rss_r,
                "hash_hex": rd["hash_hex"],
                "hash_parity": parity,
            }
            print(f"  {key:28s} {rd['median_ns']:>10d} ns/iter  {decode_results[key]['input_mb_s']:6.1f} MB/s  rss={rss_r} KiB  hash={parity}")

    # Thread scaling: 1 / 2 / 4 / 8 threads for equirect_to_cubemap_par and prefilter_specular_par.
    thread_counts = [1, 2, 4, 8]
    scaling: dict[str, dict] = {}
    for wl_name, cmd_tail in [
        ("equirect_to_cubemap_par", ["scale_equirect", str(hdr_path), "256", "2", "7", "2"]),
        ("prefilter_specular_par", ["scale_prefilter", str(hdr_path), "128", "64", "4", "64", "1", "5", "1"]),
    ]:
        runs: list[dict] = []
        base_hash: str | None = None
        for nt in thread_counts:
            env = os.environ.copy()
            env["BLOOD_THREADS"] = str(nt)
            out_s, rss_s = run_with_rss([str(blood_harness), *cmd_tail], env=env)
            sd = json.loads(out_s.strip().splitlines()[-1])
            if base_hash is None:
                base_hash = sd["hash_hex"]
            parity = "exact" if sd["hash_hex"] == base_hash else f"mismatch({sd['hash_hex']})"
            out_mbs = mb_per_s(sd["output_bytes"], sd["median_ns"])
            runs.append(
                {
                    "threads": sd["threads"],
                    "requested_threads": nt,
                    "median_ns": sd["median_ns"],
                    "p95_ns": sd["p95_ns"],
                    "output_bytes": sd["output_bytes"],
                    "output_mb_s": out_mbs,
                    "peak_rss_kb": rss_s,
                    "hash_hex": sd["hash_hex"],
                    "hash_parity": parity,
                }
            )
            print(f"  {wl_name} {nt}T: {sd['median_ns']:>10d} ns/iter  {out_mbs:7.1f} MB/s  rss={rss_s} KiB  hash={parity}")
        scaling[wl_name] = {"params": cmd_tail[2:], "runs": runs}

    # Warm Node.js/V8 WASM decode throughput
    node_bin = shutil.which("node")
    if node_bin:
        js_path = work_dir / "wasm_bench.cjs"
        js_path.write_text(NODE_WASM_BENCH_JS, encoding="utf-8")
        out_v8, rss_v8 = run_with_rss([node_bin, str(js_path), str(probe_wasm), str(hdr_path), "5", "10", "10"])
        vd = json.loads(out_v8.strip().splitlines()[-1])
        v8_ok = int(vd["par_probe_ret"]) == 2 and int(vd["probe_ret"]) >= 0
        v8_info = {
            "status": "ok" if v8_ok else "failed",
            "median_ns": vd["median_ns"],
            "p95_ns": vd["p95_ns"],
            "input_mb_s": mb_per_s(workload["input_bytes"], vd["median_ns"]),
            "peak_rss_kb": rss_v8,
            "probe_ret": vd["probe_ret"],
            "par_probe_ret": vd["par_probe_ret"],
        }
        print(f"  wasm_v8_decode:              {vd['median_ns']:>10d} ns/iter  {v8_info['input_mb_s']:6.1f} MB/s  rss={rss_v8} KiB  probe={vd['probe_ret']} par_probe={vd['par_probe_ret']} status={v8_info['status']}")
    else:
        v8_info = {"status": "skipped", "reason": "node not found"}

    cpu_model = platform.processor() or "unknown"
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    # Verify parity across all scaling runs, V8 probe, and rivals.
    # Only explicit "skipped" / "skipped_offline" bypass; "failed" MUST fail the run.
    scaling_ok = all(r["hash_parity"] == "exact" for wl in scaling.values() for r in wl["runs"])
    rivals_ok = all(
        (entry.get("status") in ("skipped", "skipped_offline"))
        or (entry.get("status") == "ok" and entry.get("hash_parity") in ("reference", "exact", "numeric_midpoint_0.5"))
        for entry in decode_results.values()
    )
    wasm_ok = v8_info.get("status") in ("ok", "skipped")
    overall_ok = scaling_ok and rivals_ok and wasm_ok

    report = {
        "schema": "blood-bench-v1",
        "repo": "TON14/blood-hdr",
        "commit": commit,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "blood_version": blood_ver,
        "host": {
            "platform": platform.platform(),
            "cpu_model": cpu_model,
            "logical_cpus": os.cpu_count() or 0,
        },
        "pins": {
            "stb_commit": STB_COMMIT,
            "stb_sha256": STB_SHA256,
            "rust_image_version": RUST_IMAGE_VERSION,
        },
        "rgbe_decode": {
            "workload": workload,
            "results": decode_results,
        },
        "thread_scaling": scaling,
        "wasm": {
            "smoke": {"raw_bytes": s_raw, "gzip9_bytes": s_gz, "imports": s_imp, "export": "hdr_smoke_probe"},
            "probe": {"raw_bytes": p_raw, "gzip9_bytes": p_gz, "imports": p_imp, "exports": ["hdr_decode_bench", "hdr_par_probe"]},
            "v8_decode": v8_info,
        },
        "parity_ok": overall_ok,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote report: {args.report}")
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(format_summary(report), encoding="utf-8")
        print(f"Wrote summary: {args.summary}")
    return 0 if overall_ok else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run blood-hdr cross-language, scaling, and WASM benchmarks")
    p.add_argument("--blood", default="blood", help="Path to Blood CLI binary")
    p.add_argument("--width", type=int, default=1024, help="Decode workload width")
    p.add_argument("--height", type=int, default=512, help="Decode workload height")
    p.add_argument("--stb-header", type=pathlib.Path, default=None, help="Optional pre-fetched stb_image.h path")
    p.add_argument("--work-dir", type=pathlib.Path, default=None, help="Persistent scratch directory")
    p.add_argument("--report", type=pathlib.Path, default=None, help="Output path for JSON report (blood-bench-v1)")
    p.add_argument("--summary", type=pathlib.Path, default=None, help="Output path for Markdown summary")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.work_dir is not None:
        wd = args.work_dir.resolve()
        wd.mkdir(parents=True, exist_ok=True)
        return execute(args, wd)
    with tempfile.TemporaryDirectory(prefix="blood-hdr-bench-") as td:
        return execute(args, pathlib.Path(td))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
