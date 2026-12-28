#!/usr/bin/env python3
"""Blender/OpenImageIO Radiance .hdr (RGBE) differential oracle for blood-hdr."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

CANONICAL_CASES = [
    "const_white.hdr",
    "hdr_sun_rle.hdr",
    "hdr_sun_flat.hdr",
    "blender_written.hdr",
    "tiny_4x1.hdr",
]
MAX_REL_TOL = 1e-3

_READ_HDR_SCRIPT = """
import bpy
import numpy as np
import sys

args = sys.argv[sys.argv.index("--") + 1:]
hdr_path, npy_path = args[0], args[1]
img = bpy.data.images.load(hdr_path)
w, h = img.size[0], img.size[1]
px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, :3]
# Blender stores bottom-to-top; flip to top-to-bottom to match -Y.
px = px[::-1, :, :]
np.save(npy_path, px)
"""

_WRITE_BLENDER_HDR_SCRIPT = """
import bpy
import numpy as np
import sys

args = sys.argv[sys.argv.index("--") + 1:]
out_path = args[0]
w, h = 48, 24
img = bpy.data.images.new("t", width=w, height=h, alpha=False, float_buffer=True)
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
rgba = np.ones((h, w, 4), dtype=np.float32)
rgba[:, :, 0] = (xx / w) * 8.0
rgba[:, :, 1] = (yy / h) * 3.0
rgba[:, :, 2] = 0.5 + 15.0 * ((xx == 10) & (yy == 5))
img.pixels[:] = rgba.ravel()
img.filepath_raw = out_path
img.file_format = "HDR"
img.save()
"""


def write_rgbe_raw(path: pathlib.Path, rgb: np.ndarray, rle: bool = True) -> None:
    """Write float32 RGB (H, W, 3) to Radiance .hdr (new-style RLE or flat)."""
    h, w, _ = rgb.shape
    c = np.maximum(rgb, 0.0)
    maxc = c.max(axis=2)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = maxc >= 1e-32
    m, e = np.frexp(maxc[nz])
    scale = (m * 256.0) / maxc[nz]
    rgbe[nz, 0] = np.clip(c[nz, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 1] = np.clip(c[nz, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 2] = np.clip(c[nz, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 3] = np.clip(e + 128, 0, 255).astype(np.uint8)
    with path.open("wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode("ascii"))
        if not rle or w < 8 or w > 0x7FFF:
            f.write(rgbe.tobytes())
        else:
            for y in range(h):
                f.write(bytes([2, 2, (w >> 8) & 0xFF, w & 0xFF]))
                for ch in range(4):
                    row = rgbe[y, :, ch]
                    i = 0
                    while i < w:
                        j = i + 1
                        while j < w and j - i < 127 and row[j] == row[i]:
                            j += 1
                        if j - i >= 4:
                            f.write(bytes([128 + (j - i), int(row[i])]))
                            i = j
                        else:
                            k = i
                            while k < w and k - i < 128:
                                r2 = k + 1
                                while r2 < w and r2 - k < 4 and row[r2] == row[k]:
                                    r2 += 1
                                if r2 - k >= 4:
                                    break
                                k += 1
                            if k == i:
                                k = min(i + 1, w)
                            f.write(bytes([k - i]))
                            f.write(row[i:k].tobytes())
                            i = k


def run_blender_script(blender: str, script: str, script_args: list[str]) -> None:
    cmd = [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", script, "--", *script_args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout)[-800:]
        raise RuntimeError(f"Blender failed (rc={res.returncode}): {tail}")


def read_blender_hdr(blender: str, path: pathlib.Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tf:
        npy_path = pathlib.Path(tf.name)
    try:
        run_blender_script(blender, _READ_HDR_SCRIPT, [str(path.resolve()), str(npy_path)])
        return np.load(npy_path)
    finally:
        if npy_path.exists():
            npy_path.unlink()


def generate_refs(blender: str, ref_dir: pathlib.Path) -> list[dict]:
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1. Constant sky (tests SH9 & energy).
    const_sky = np.full((16, 32, 3), [1.0, 1.0, 1.0], dtype=np.float32)
    write_rgbe_raw(ref_dir / "const_white.hdr", const_sky, rle=True)

    # 2. High dynamic range gradient + bright sun (values > 100.0).
    h, w = 32, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    grad = np.zeros((h, w, 3), dtype=np.float32)
    grad[:, :, 0] = 0.05 + 2.5 * u
    grad[:, :, 1] = 0.08 + 1.8 * (1.0 - v)
    grad[:, :, 2] = 0.25 + 4.0 * ((1.0 - v) ** 2)
    sun = np.exp(-((u - 0.3) ** 2 + (v - 0.25) ** 2) / 0.002) * 120.0
    grad[:, :, 0] += sun * 1.0
    grad[:, :, 1] += sun * 0.92
    grad[:, :, 2] += sun * 0.75
    write_rgbe_raw(ref_dir / "hdr_sun_rle.hdr", grad, rle=True)
    write_rgbe_raw(ref_dir / "hdr_sun_flat.hdr", grad, rle=False)

    # 3. Blender-written RGBE .hdr (tests third-party OpenImageIO encoder).
    blender_out = ref_dir / "blender_written.hdr"
    run_blender_script(blender, _WRITE_BLENDER_HDR_SCRIPT, [str(blender_out.resolve())])

    # 4. Tiny non-RLE (width < 8).
    tiny = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 10.0]]], dtype=np.float32)
    write_rgbe_raw(ref_dir / "tiny_4x1.hdr", tiny, rle=False)

    # Save Blender-decoded golden arrays for all 5 files using relative filenames.
    manifest: list[dict] = []
    for name in CANONICAL_CASES:
        hdr_path = ref_dir / name
        arr = read_blender_hdr(blender, hdr_path)
        npy_name = f"{name}.npy"
        npy_path = ref_dir / npy_name
        np.save(npy_path, arr)
        manifest.append(
            {
                "name": name,
                "file": name,
                "npy": npy_name,
                "w": int(arr.shape[1]),
                "h": int(arr.shape[0]),
                "max_val": float(arr.max()),
                "mean": [float(arr[:, :, c].mean()) for c in range(3)],
            }
        )
        print(
            f"  ref {name:22s} {arr.shape[1]}x{arr.shape[0]} "
            f"max={arr.max():.3f} mean={[round(float(arr[:, :, c].mean()), 4) for c in range(3)]}"
        )

    cases_path = ref_dir / "cases.json"
    cases_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cases_path}")
    return manifest


def load_case_list(ref_dir: pathlib.Path) -> list[dict]:
    cases_path = ref_dir / "cases.json"
    if cases_path.is_file():
        raw_cases = json.loads(cases_path.read_text(encoding="utf-8"))
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f"invalid or empty case manifest: {cases_path}")
        entries = []
        for entry in raw_cases:
            name = str(entry["name"])
            hdr_rel = os.path.basename(str(entry.get("file") or entry.get("path") or name))
            npy_rel = os.path.basename(str(entry.get("npy") or f"{hdr_rel}.npy"))
            entries.append({"name": name, "hdr": ref_dir / hdr_rel, "npy": ref_dir / npy_rel})
        return entries

    entries = []
    for name in CANONICAL_CASES:
        entries.append({"name": name, "hdr": ref_dir / name, "npy": ref_dir / f"{name}.npy"})
    return entries


def sanitize_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def compare_refs(blender: str, cli_bin: pathlib.Path, ref_dir: pathlib.Path, work_dir: pathlib.Path) -> dict:
    cases = load_case_list(ref_dir)
    if not cases:
        raise ValueError(f"zero oracle cases found in {ref_dir}")

    work_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    fails = 0

    for entry in cases:
        name = entry["name"]
        hdr_path = entry["hdr"]
        npy_path = entry["npy"]
        if not hdr_path.is_file() or not npy_path.is_file():
            fails += 1
            msg = f"missing reference file(s): {hdr_path.name} / {npy_path.name}"
            print(f"  FAIL {name:22s} {msg}")
            results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
            continue

        with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".f32", delete=False) as tf:
            out_raw = pathlib.Path(tf.name)
        try:
            proc = subprocess.run([str(cli_bin), "decode", str(hdr_path), str(out_raw)], capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                fails += 1
                msg = f"rc={proc.returncode} {proc.stdout.strip()} {proc.stderr.strip()}".strip()
                print(f"  FAIL {name:22s} {msg}")
                results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
                continue

            raw = out_raw.read_bytes()
            if len(raw) < 8:
                fails += 1
                msg = f"truncated output ({len(raw)} bytes)"
                print(f"  FAIL {name:22s} {msg}")
                results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
                continue

            w, h = struct.unpack_from("<II", raw, 0)
            expected_bytes = 8 + w * h * 3 * 4
            if w == 0 or h == 0 or len(raw) != expected_bytes:
                fails += 1
                msg = f"bad output payload: {w}x{h}, got {len(raw)} bytes, expected {expected_bytes}"
                print(f"  FAIL {name:22s} {msg}")
                results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
                continue

            got = np.frombuffer(raw, dtype="<f4", offset=8).reshape((h, w, 3))
            ref = np.load(npy_path)
            if ref.dtype != np.float32:
                fails += 1
                msg = f"unexpected reference dtype {ref.dtype} (expected float32)"
                print(f"  FAIL {name:22s} {msg}")
                results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
                continue
            if got.shape != ref.shape:
                fails += 1
                msg = f"shape {got.shape} != {ref.shape}"
                print(f"  FAIL {name:22s} {msg}")
                results.append({"name": name, "kind": "decode", "status": "FAIL", "error": msg})
                continue

            finite = bool(np.isfinite(got).all() and np.isfinite(ref).all())
            got64 = got.astype(np.float64)
            ref64 = ref.astype(np.float64)
            diff = np.abs(got64 - ref64)
            rel = diff / np.maximum(np.abs(ref64), 1e-3)
            max_abs = float(diff.max())
            max_rel = float(rel.max())
            ok = finite and max_rel <= MAX_REL_TOL
            if not ok:
                fails += 1
            status = "PASS" if ok else "FAIL"
            print(f"  {status} {name:22s} {w}x{h} max_abs={max_abs:.2e} max_rel={max_rel:.2e} {proc.stdout.strip()}")
            rec = {
                "name": name,
                "kind": "decode",
                "width": int(w),
                "height": int(h),
                "max_abs": sanitize_float(max_abs),
                "max_rel": sanitize_float(max_rel),
                "finite": finite,
                "status": status,
            }
            if not finite:
                rec["error"] = "non-finite float32 value detected"
            results.append(rec)
        finally:
            if out_raw.exists():
                out_raw.unlink()

    # Round-trip blood-encoded HDR back into Blender OpenImageIO.
    src_hdr = ref_dir / "hdr_sun_rle.hdr"
    src_npy = ref_dir / "hdr_sun_rle.hdr.npy"
    rt_name = "blender_rt_sun"
    if not src_hdr.is_file() or not src_npy.is_file():
        fails += 1
        msg = "missing hdr_sun_rle.hdr or hdr_sun_rle.hdr.npy for round-trip"
        print(f"  FAIL {rt_name:22s} {msg}")
        results.append({"name": rt_name, "kind": "roundtrip", "status": "FAIL", "error": msg})
    else:
        with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".hdr", delete=False) as tf:
            rt_hdr = pathlib.Path(tf.name)
        try:
            proc = subprocess.run([str(cli_bin), "roundtrip", str(src_hdr), str(rt_hdr)], capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                fails += 1
                msg = f"rc={proc.returncode} {proc.stdout.strip()} {proc.stderr.strip()}".strip()
                print(f"  FAIL {rt_name:22s} {msg}")
                results.append({"name": rt_name, "kind": "roundtrip", "status": "FAIL", "error": msg})
            else:
                try:
                    ref = np.load(src_npy)
                    got_b = read_blender_hdr(blender, rt_hdr)
                except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as exc:
                    fails += 1
                    msg = f"Blender round-trip read failed: {exc}"
                    print(f"  FAIL {rt_name:22s} {msg}")
                    results.append({"name": rt_name, "kind": "roundtrip", "status": "FAIL", "error": msg})
                else:
                    if ref.dtype != np.float32:
                        fails += 1
                        msg = f"unexpected reference dtype {ref.dtype} (expected float32)"
                        print(f"  FAIL {rt_name:22s} {msg}")
                        results.append({"name": rt_name, "kind": "roundtrip", "status": "FAIL", "error": msg})
                    elif got_b.shape != ref.shape:
                        fails += 1
                        msg = f"shape {got_b.shape} != {ref.shape}"
                        print(f"  FAIL {rt_name:22s} {msg}")
                        results.append({"name": rt_name, "kind": "roundtrip", "status": "FAIL", "error": msg})
                    else:
                        finite = bool(np.isfinite(got_b).all() and np.isfinite(ref).all())
                        got64 = got_b.astype(np.float64)
                        ref64 = ref.astype(np.float64)
                        diff = np.abs(got64 - ref64)
                        max_abs = float(diff.max())
                        max_rel = float((diff / np.maximum(np.abs(ref64), 1e-3)).max())
                        ok = finite and max_rel <= MAX_REL_TOL
                        if not ok:
                            fails += 1
                        status = "PASS" if ok else "FAIL"
                        print(
                            f"  {status} {rt_name:22s} {got_b.shape[1]}x{got_b.shape[0]} "
                            f"max_abs={max_abs:.2e} max_rel={max_rel:.2e} {proc.stdout.strip()}"
                        )
                        rec = {
                            "name": rt_name,
                            "kind": "roundtrip",
                            "width": int(got_b.shape[1]),
                            "height": int(got_b.shape[0]),
                            "max_abs": sanitize_float(max_abs),
                            "max_rel": sanitize_float(max_rel),
                            "finite": finite,
                            "status": status,
                        }
                        if not finite:
                            rec["error"] = "non-finite float32 value detected"
                        results.append(rec)
        finally:
            if rt_hdr.exists():
                rt_hdr.unlink()

    total = len(results)
    passed = total - fails
    return {
        "name": "hdr_oracle",
        "status": "PASS" if total > 0 and fails == 0 else "FAIL",
        "total": total,
        "passed": passed,
        "failed": fails,
        "skipped": 0,
        "false_accepts": 0,
        "tolerance_max_rel": MAX_REL_TOL,
        "cases": results,
    }


def format_summary(suite: dict) -> str:
    lines = [
        f"## hdr_oracle: {suite['status']} ({suite['passed']}/{suite['total']} passed)",
        "",
        f"Tolerance: `max_rel <= {suite['tolerance_max_rel']:.0e}` (all finite float32)",
        "",
        "| Case | Kind | Size | max_abs | max_rel | Status | Detail |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for case in suite["cases"]:
        dims = f"{case['width']}x{case['height']}" if "width" in case else "-"
        max_abs = f"{case['max_abs']:.2e}" if case.get("max_abs") is not None else ("non-finite" if "max_abs" in case else "-")
        max_rel = f"{case['max_rel']:.2e}" if case.get("max_rel") is not None else ("non-finite" if "max_rel" in case else "-")
        detail = str(case.get("error", "")).replace("|", "\\|").replace("\n", " ") or "-"
        lines.append(
            f"| `{case['name']}` | {case.get('kind', '-')} | {dims} | {max_abs} | {max_rel} | {case['status']} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(suite: dict, report_path: pathlib.Path | None, summary_path: pathlib.Path | None) -> None:
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(suite, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(format_summary(suite), encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blender/OpenImageIO Radiance .hdr differential oracle")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate deterministic .hdr inputs and Blender golden .npy references")
    p_gen.add_argument("--work-dir", type=pathlib.Path, required=True, help="Working directory (refs written under <work-dir>/ref)")
    p_gen.add_argument("--ref-dir", type=pathlib.Path, default=None, help="Override reference output directory")
    p_gen.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Path to Blender binary")

    p_cmp = sub.add_parser("compare", help="Compare hdr_oracle_cli outputs against Blender golden references")
    p_cmp.add_argument("--cli", type=pathlib.Path, required=True, help="Path to compiled hdr_oracle_cli binary")
    p_cmp.add_argument("--work-dir", type=pathlib.Path, required=True, help="Scratch working directory")
    p_cmp.add_argument("--ref-dir", type=pathlib.Path, default=None, help="Reference directory (defaults to <work-dir>/ref)")
    p_cmp.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Path to Blender binary")
    p_cmp.add_argument("--report", type=pathlib.Path, default=None, help="Write suite JSON report to path")
    p_cmp.add_argument("--summary", type=pathlib.Path, default=None, help="Write Markdown summary to path")

    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    ref_dir = args.ref_dir if args.ref_dir is not None else args.work_dir / "ref"
    if args.command == "generate":
        generate_refs(args.blender, ref_dir.resolve())
        return 0
    if args.command == "compare":
        suite = compare_refs(args.blender, args.cli.resolve(), ref_dir.resolve(), args.work_dir.resolve())
        write_outputs(suite, args.report, args.summary)
        return 0 if suite["status"] == "PASS" and suite["total"] > 0 else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
