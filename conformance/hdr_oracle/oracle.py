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
    "extreme_hdr_6500.hdr",
]
MAX_REL_TOL = 1e-3
MAX_ABS_EQUIRECT = 1e-5
MAX_ABS_SH9 = 1e-4
MAX_ABS_PREFILTER = 1e-4
CONST_SKY_TOL = 1e-4

ORIENTATIONS = [
    ("-Y", "+X"),
    ("-Y", "-X"),
    ("+Y", "+X"),
    ("+Y", "-X"),
]

# Test directions for eval_sh9: 6 cardinal axes, 8 corners, non-unit, tiny, and steep off-axis vectors.
EVAL_DIRS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [3.0, -1.5, 0.7],
        [0.01, -0.99, 0.02],
    ],
    dtype=np.float32,
)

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

    # 5. Extreme HDR stress panorama (radiance > 5000.0).
    eh, ew = 32, 64
    eyy, exx = np.mgrid[0:eh, 0:ew].astype(np.float32)
    eu = exx / ew
    ev = eyy / eh
    ext = np.zeros((eh, ew, 3), dtype=np.float32)
    ext[:, :, 0] = 0.2 + 4.0 * eu
    ext[:, :, 1] = 0.1 + 3.0 * (1.0 - ev)
    ext[:, :, 2] = 0.3 + 5.0 * (ev ** 2)
    big_sun = np.exp(-((eu - 0.65) ** 2 + (ev - 0.35) ** 2) / 0.0015) * 6500.0
    ext[:, :, 0] += big_sun * 1.0
    ext[:, :, 1] += big_sun * 0.85
    ext[:, :, 2] += big_sun * 0.6
    ext[2, 5] = [5200.0, 120.0, 40.0]
    write_rgbe_raw(ref_dir / "extreme_hdr_6500.hdr", ext, rle=True)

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


def encode_rgbe_bytes(rgb: np.ndarray) -> np.ndarray:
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
    return rgbe


def decode_rgbe_array(rgbe: np.ndarray) -> np.ndarray:
    out = np.zeros(rgbe.shape[:2] + (3,), dtype=np.float32)
    e = rgbe[:, :, 3]
    nz = e != 0
    scale = np.ldexp(1.0, e[nz].astype(np.int32) - 128 - 8).astype(np.float32)
    out[nz, 0] = rgbe[nz, 0].astype(np.float32) * scale
    out[nz, 1] = rgbe[nz, 1].astype(np.float32) * scale
    out[nz, 2] = rgbe[nz, 2].astype(np.float32) * scale
    return out


def np_face_dirs(face: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inv = 2.0 / float(size)
    coords = (np.arange(size, dtype=np.float64) + 0.5) * inv - 1.0
    uu, vv = np.meshgrid(coords, coords)
    if face == 0:
        dx, dy, dz = np.ones_like(uu), -vv, -uu
    elif face == 1:
        dx, dy, dz = -np.ones_like(uu), -vv, uu
    elif face == 2:
        dx, dy, dz = uu, np.ones_like(uu), vv
    elif face == 3:
        dx, dy, dz = uu, -np.ones_like(uu), -vv
    elif face == 4:
        dx, dy, dz = uu, -vv, np.ones_like(uu)
    else:
        dx, dy, dz = -uu, -vv, -np.ones_like(uu)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)
    return dirs, uu, vv


def np_face_dirs_f32(face: int, size: int) -> np.ndarray:
    inv = np.float32(2.0) / np.float32(size)
    coords = (np.arange(size, dtype=np.float32) + np.float32(0.5)) * inv - np.float32(1.0)
    uu, vv = np.meshgrid(coords, coords)
    if face == 0:
        dx, dy, dz = np.ones_like(uu), -vv, -uu
    elif face == 1:
        dx, dy, dz = -np.ones_like(uu), -vv, uu
    elif face == 2:
        dx, dy, dz = uu, np.ones_like(uu), vv
    elif face == 3:
        dx, dy, dz = uu, -np.ones_like(uu), -vv
    elif face == 4:
        dx, dy, dz = uu, -vv, np.ones_like(uu)
    else:
        dx, dy, dz = -uu, -vv, -np.ones_like(uu)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    return np.stack([dx / norm, dy / norm, dz / norm], axis=-1).astype(np.float32)


def np_equirect_to_cubemap_f32(img: np.ndarray, face_size: int) -> np.ndarray:
    h, w, _ = img.shape
    src = img.astype(np.float32)
    faces = np.zeros((6, face_size, face_size, 3), dtype=np.float32)
    half_inv_pi = np.float32(0.5 / math.pi)
    inv_pi = np.float32(1.0 / math.pi)
    wf, hf = np.float32(w), np.float32(h)
    for f in range(6):
        dirs = np_face_dirs_f32(f, face_size)
        phi = np.arctan2(dirs[:, :, 2], dirs[:, :, 0])
        u = phi * half_inv_pi + np.float32(0.5)
        v = np.arccos(np.clip(dirs[:, :, 1], np.float32(-1.0), np.float32(1.0))) * inv_pi
        fx = np.mod(u, np.float32(1.0)) * wf - np.float32(0.5)
        fy = np.clip(v * hf - np.float32(0.5), np.float32(0.0), np.float32(max(h - 1, 0)))
        x0f = np.floor(fx)
        y0f = np.floor(fy)
        tx = (fx - x0f)[..., None]
        ty = (fy - y0f)[..., None]
        x0 = np.mod(x0f.astype(np.int64), w)
        x1 = np.mod(x0 + 1, w)
        y0 = np.clip(y0f.astype(np.int64), 0, h - 1)
        y1 = np.clip(y0f.astype(np.int64) + 1, 0, h - 1)
        wx0 = np.float32(1.0) - tx
        wy0 = np.float32(1.0) - ty
        c00, c10, c01, c11 = src[y0, x0], src[y0, x1], src[y1, x0], src[y1, x1]
        faces[f] = (c00 * wx0 + c10 * tx) * wy0 + (c01 * wx0 + c11 * tx) * ty
    return faces


def np_sample_cubemap_f32(faces: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    fs = faces.shape[1]
    d_in = dirs.astype(np.float32)
    norms = np.linalg.norm(d_in, axis=-1, keepdims=True)
    d = np.where(norms > np.float32(1e-12), d_in / np.maximum(norms, np.float32(1e-12)), np.array([0.0, 0.0, 1.0], np.float32))
    ax, ay, az = np.abs(d[..., 0]), np.abs(d[..., 1]), np.abs(d[..., 2])
    face = np.zeros(d.shape[:-1], dtype=np.int64)
    u = np.zeros(d.shape[:-1], dtype=np.float32)
    v = np.zeros(d.shape[:-1], dtype=np.float32)
    mx = (ax >= ay) & (ax >= az)
    my = (~mx) & (ay >= ax) & (ay >= az)
    mz = (~mx) & (~my)
    for cond, fi, fu, fv in [
        (mx & (d[..., 0] > 0.0), 0, -d[..., 2] / np.maximum(ax, 1e-30), -d[..., 1] / np.maximum(ax, 1e-30)),
        (mx & (d[..., 0] <= 0.0), 1, d[..., 2] / np.maximum(ax, 1e-30), -d[..., 1] / np.maximum(ax, 1e-30)),
        (my & (d[..., 1] > 0.0), 2, d[..., 0] / np.maximum(ay, 1e-30), d[..., 2] / np.maximum(ay, 1e-30)),
        (my & (d[..., 1] <= 0.0), 3, d[..., 0] / np.maximum(ay, 1e-30), -d[..., 2] / np.maximum(ay, 1e-30)),
        (mz & (d[..., 2] > 0.0), 4, d[..., 0] / np.maximum(az, 1e-30), -d[..., 1] / np.maximum(az, 1e-30)),
        (mz & (d[..., 2] <= 0.0), 5, -d[..., 0] / np.maximum(az, 1e-30), -d[..., 1] / np.maximum(az, 1e-30)),
    ]:
        face[cond] = fi
        u[cond] = fu[cond]
        v[cond] = fv[cond]
    fsf = np.float32(fs)
    ix = np.clip(np.floor((u * np.float32(0.5) + np.float32(0.5)) * fsf), np.float32(0.0), np.float32(fs - 1)).astype(np.int64)
    iy = np.clip(np.floor((v * np.float32(0.5) + np.float32(0.5)) * fsf), np.float32(0.0), np.float32(fs - 1)).astype(np.int64)
    return faces[face, iy, ix]


def np_prefilter_specular_f32(faces: np.ndarray, base_size: int, mip_count: int, samples: int) -> list[np.ndarray]:
    si = np.arange(samples, dtype=np.uint32)
    xi_x = si.astype(np.float32) / np.float32(samples)
    xi_y = np_radical_inverse_vdc(si).astype(np.float32)
    two_pi = np.float32(2.0 * math.pi)
    mips: list[np.ndarray] = []
    for mip in range(mip_count):
        size = max(1, base_size >> mip)
        rough = np.float32(mip) / np.float32(mip_count - 1) if mip_count > 1 else np.float32(0.0)
        out = np.zeros((6, size, size, 3), dtype=np.float32)
        if rough <= np.float32(0.001):
            for f in range(6):
                out[f] = np_sample_cubemap_f32(faces, np_face_dirs_f32(f, size))
        else:
            a = rough * rough
            phi = two_pi * xi_x
            cos_t = np.sqrt((np.float32(1.0) - xi_y) / (np.float32(1.0) + (a * a - np.float32(1.0)) * xi_y))
            sin_t = np.sqrt(np.maximum(np.float32(1.0) - cos_t * cos_t, np.float32(0.0)))
            hx = np.cos(phi) * sin_t
            hy = np.sin(phi) * sin_t
            hz = cos_t
            for f in range(6):
                dirs = np_face_dirs_f32(f, size)
                up = np.where(
                    np.abs(dirs[..., 2:3]) < np.float32(0.999),
                    np.array([0.0, 0.0, 1.0], np.float32),
                    np.array([1.0, 0.0, 0.0], np.float32),
                )
                tangent = np.cross(up, dirs)
                tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), np.float32(1e-12))
                bitangent = np.cross(dirs, tangent)
                h_vec = (
                    tangent[:, :, None, :] * hx[None, None, :, None]
                    + bitangent[:, :, None, :] * hy[None, None, :, None]
                    + dirs[:, :, None, :] * hz[None, None, :, None]
                )
                h_vec /= np.maximum(np.linalg.norm(h_vec, axis=-1, keepdims=True), np.float32(1e-12))
                ndh = np.sum(dirs[:, :, None, :] * h_vec, axis=-1, keepdims=True)
                l_vec = np.float32(2.0) * ndh * h_vec - dirs[:, :, None, :]
                ndl = np.maximum(np.sum(dirs[:, :, None, :] * l_vec, axis=-1), np.float32(0.0))
                col = np_sample_cubemap_f32(faces, l_vec)
                w_tot = ndl.sum(axis=-1, keepdims=True)
                acc = (col * ndl[..., None]).sum(axis=-2)
                out[f] = np.where(w_tot > np.float32(0.0), acc / np.maximum(w_tot, np.float32(1e-12)), np.float32(0.0))
        mips.append(out)
    return mips


def np_equirect_to_cubemap(img: np.ndarray, face_size: int) -> np.ndarray:
    h, w, _ = img.shape
    img64 = img.astype(np.float64)
    faces = np.zeros((6, face_size, face_size, 3), dtype=np.float64)
    for f in range(6):
        dirs, _, _ = np_face_dirs(f, face_size)
        phi = np.arctan2(dirs[:, :, 2], dirs[:, :, 0])
        u = phi * (0.5 / math.pi) + 0.5
        v = np.arccos(np.clip(dirs[:, :, 1], -1.0, 1.0)) / math.pi
        fx = np.mod(u, 1.0) * float(w) - 0.5
        fy = np.clip(v * float(h) - 0.5, 0.0, max(float(h) - 1.0, 0.0))
        x0f = np.floor(fx)
        y0f = np.floor(fy)
        tx = (fx - x0f)[..., None]
        ty = (fy - y0f)[..., None]
        x0 = np.mod(x0f.astype(np.int64), w)
        x1 = np.mod(x0 + 1, w)
        y0 = np.clip(y0f.astype(np.int64), 0, h - 1)
        y1 = np.clip(y0f.astype(np.int64) + 1, 0, h - 1)
        c00 = img64[y0, x0]
        c10 = img64[y0, x1]
        c01 = img64[y1, x0]
        c11 = img64[y1, x1]
        faces[f] = (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty
    return faces.astype(np.float32)


def np_sample_cubemap(faces: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    fs = faces.shape[1]
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    d = np.where(norms > 1e-12, dirs / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    ax, ay, az = np.abs(d[..., 0]), np.abs(d[..., 1]), np.abs(d[..., 2])
    face = np.zeros(d.shape[:-1], dtype=np.int64)
    u = np.zeros(d.shape[:-1], dtype=np.float64)
    v = np.zeros(d.shape[:-1], dtype=np.float64)

    mx = (ax >= ay) & (ax >= az)
    my = (~mx) & (ay >= ax) & (ay >= az)
    mz = (~mx) & (~my)

    px = mx & (d[..., 0] > 0.0)
    nx = mx & (~(d[..., 0] > 0.0))
    py = my & (d[..., 1] > 0.0)
    ny = my & (~(d[..., 1] > 0.0))
    pz = mz & (d[..., 2] > 0.0)
    nz = mz & (~(d[..., 2] > 0.0))

    face[px], u[px], v[px] = 0, -d[px, 2] / ax[px], -d[px, 1] / ax[px]
    face[nx], u[nx], v[nx] = 1, d[nx, 2] / ax[nx], -d[nx, 1] / ax[nx]
    face[py], u[py], v[py] = 2, d[py, 0] / ay[py], d[py, 2] / ay[py]
    face[ny], u[ny], v[ny] = 3, d[ny, 0] / ay[ny], -d[ny, 2] / ay[ny]
    face[pz], u[pz], v[pz] = 4, d[pz, 0] / az[pz], -d[pz, 1] / az[pz]
    face[nz], u[nz], v[nz] = 5, -d[nz, 0] / az[nz], -d[nz, 1] / az[nz]

    ix = np.clip(np.floor((u * 0.5 + 0.5) * float(fs)), 0, fs - 1).astype(np.int64)
    iy = np.clip(np.floor((v * 0.5 + 0.5) * float(fs)), 0, fs - 1).astype(np.int64)
    return faces[face, iy, ix]


def np_compute_sh9_irradiance(faces: np.ndarray) -> np.ndarray:
    fs = faces.shape[1]
    acc = np.zeros((9, 3), dtype=np.float64)
    w_sum = 0.0
    for f in range(6):
        d, uu, vv = np_face_dirs(f, fs)
        tmp = 1.0 + uu * uu + vv * vv
        dw = 1.0 / (tmp * np.sqrt(tmp))
        w_sum += float(dw.sum())
        rgb = faces[f].astype(np.float64) * dw[..., None]
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        basis = [
            np.full_like(x, 0.282095),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ]
        for k in range(9):
            acc[k] += (rgb * basis[k][..., None]).sum(axis=(0, 1))
    scale = (4.0 * math.pi) / max(w_sum, 1e-6)
    conv = np.array(
        [
            0.282095,
            (2.0 / 3.0) * 0.488603,
            (2.0 / 3.0) * 0.488603,
            (2.0 / 3.0) * 0.488603,
            0.25 * 1.092548,
            0.25 * 1.092548,
            0.25 * 0.315392,
            0.25 * 1.092548,
            0.25 * 0.546274,
        ],
        dtype=np.float64,
    )
    return (acc * (scale * conv)[:, None]).astype(np.float32)


def np_eval_sh9(coeffs: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    c64 = coeffs.astype(np.float64)
    out = np.zeros((dirs.shape[0], 3), dtype=np.float64)
    for i, d_raw in enumerate(dirs.astype(np.float64)):
        norm = float(np.linalg.norm(d_raw))
        n = d_raw / norm if np.isfinite(d_raw).all() and norm > 1e-12 else np.array([0.0, 1.0, 0.0])
        x, y, z = n[0], n[1], n[2]
        b = np.array([1.0, y, z, x, x * y, y * z, 3.0 * z * z - 1.0, x * z, x * x - y * y], dtype=np.float64)
        out[i] = np.maximum(b @ c64, 0.0)
    return out.astype(np.float32)


def np_radical_inverse_vdc(bits_arr: np.ndarray) -> np.ndarray:
    b = bits_arr.astype(np.uint32)
    b = (b << 16) | (b >> 16)
    b = ((b & 0x55555555) << 1) | ((b & 0xAAAAAAAA) >> 1)
    b = ((b & 0x33333333) << 2) | ((b & 0xCCCCCCCC) >> 2)
    b = ((b & 0x0F0F0F0F) << 4) | ((b & 0xF0F0F0F0) >> 4)
    b = ((b & 0x00FF00FF) << 8) | ((b & 0xFF00FF00) >> 8)
    return b.astype(np.float64) * 2.3283064365386963e-10


def np_prefilter_specular(faces: np.ndarray, base_size: int, mip_count: int, samples: int) -> list[np.ndarray]:
    si = np.arange(samples, dtype=np.uint32)
    xi_x = si.astype(np.float64) / float(samples)
    xi_y = np_radical_inverse_vdc(si)
    mips: list[np.ndarray] = []
    for mip in range(mip_count):
        size = max(1, base_size >> mip)
        rough = float(mip) / float(mip_count - 1) if mip_count > 1 else 0.0
        out = np.zeros((6, size, size, 3), dtype=np.float64)
        if rough <= 0.001:
            for f in range(6):
                dirs, _, _ = np_face_dirs(f, size)
                out[f] = np_sample_cubemap(faces.astype(np.float64), dirs)
        else:
            a = rough * rough
            phi = 2.0 * math.pi * xi_x
            cos_t = np.sqrt((1.0 - xi_y) / (1.0 + (a * a - 1.0) * xi_y))
            sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
            hx = np.cos(phi) * sin_t
            hy = np.sin(phi) * sin_t
            hz = cos_t
            faces64 = faces.astype(np.float64)
            for f in range(6):
                dirs, _, _ = np_face_dirs(f, size)
                up = np.where(
                    np.abs(dirs[..., 2:3]) < 0.999,
                    np.array([0.0, 0.0, 1.0]),
                    np.array([1.0, 0.0, 0.0]),
                )
                tangent = np.cross(up, dirs)
                tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
                bitangent = np.cross(dirs, tangent)
                # (size, size, samples, 3)
                h_vec = (
                    tangent[:, :, None, :] * hx[None, None, :, None]
                    + bitangent[:, :, None, :] * hy[None, None, :, None]
                    + dirs[:, :, None, :] * hz[None, None, :, None]
                )
                h_vec /= np.maximum(np.linalg.norm(h_vec, axis=-1, keepdims=True), 1e-12)
                ndh = np.sum(dirs[:, :, None, :] * h_vec, axis=-1, keepdims=True)
                l_vec = 2.0 * ndh * h_vec - dirs[:, :, None, :]
                ndl = np.maximum(np.sum(dirs[:, :, None, :] * l_vec, axis=-1), 0.0)
                c = np_sample_cubemap(faces64, l_vec)
                w_tot = ndl.sum(axis=-1, keepdims=True)
                acc = (c * ndl[..., None]).sum(axis=-2)
                out[f] = np.where(w_tot > 0.0, acc / np.maximum(w_tot, 1e-12), 0.0)
        mips.append(out.astype(np.float32))
    return mips


def np_prefilter_boundary_mask(cm_size: int, base_size: int, mip_count: int, samples: int, eps: float = 1e-4) -> list[np.ndarray]:
    """Return per-mip (6, size, size) bool mask of pixels with any GGX ray within `eps` of a cube seam or texel edge."""
    si = np.arange(samples, dtype=np.uint32)
    xi_x = si.astype(np.float32) / np.float32(samples)
    xi_y = np_radical_inverse_vdc(si).astype(np.float32)
    two_pi = np.float32(2.0 * math.pi)
    masks: list[np.ndarray] = []
    for mip in range(mip_count):
        size = max(1, base_size >> mip)
        rough = np.float32(mip) / np.float32(mip_count - 1) if mip_count > 1 else np.float32(0.0)
        mask = np.zeros((6, size, size), dtype=bool)
        if rough > np.float32(0.001):
            a = rough * rough
            phi = two_pi * xi_x
            cos_t = np.sqrt((np.float32(1.0) - xi_y) / (np.float32(1.0) + (a * a - np.float32(1.0)) * xi_y))
            sin_t = np.sqrt(np.maximum(np.float32(1.0) - cos_t * cos_t, np.float32(0.0)))
            hx = np.cos(phi) * sin_t
            hy = np.sin(phi) * sin_t
            hz = cos_t
            fsf = np.float32(cm_size)
            for f in range(6):
                dirs = np_face_dirs_f32(f, size)
                up = np.where(
                    np.abs(dirs[..., 2:3]) < np.float32(0.999),
                    np.array([0.0, 0.0, 1.0], np.float32),
                    np.array([1.0, 0.0, 0.0], np.float32),
                )
                tangent = np.cross(up, dirs)
                tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), np.float32(1e-12))
                bitangent = np.cross(dirs, tangent)
                h_vec = (
                    tangent[:, :, None, :] * hx[None, None, :, None]
                    + bitangent[:, :, None, :] * hy[None, None, :, None]
                    + dirs[:, :, None, :] * hz[None, None, :, None]
                )
                h_vec /= np.maximum(np.linalg.norm(h_vec, axis=-1, keepdims=True), np.float32(1e-12))
                ndh = np.sum(dirs[:, :, None, :] * h_vec, axis=-1, keepdims=True)
                l_vec = np.float32(2.0) * ndh * h_vec - dirs[:, :, None, :]
                ax, ay, az = np.abs(l_vec[..., 0]), np.abs(l_vec[..., 1]), np.abs(l_vec[..., 2])
                ma = np.maximum(ax, np.maximum(ay, az))
                near_seam = (
                    ((ax == ma) & ((ma - ay) < eps))
                    | ((ax == ma) & ((ma - az) < eps))
                    | ((ay == ma) & ((ma - ax) < eps))
                    | ((ay == ma) & ((ma - az) < eps))
                    | ((az == ma) & ((ma - ax) < eps))
                    | ((az == ma) & ((ma - ay) < eps))
                )
                mx = (ax >= ay) & (ax >= az)
                my = (~mx) & (ay >= ax) & (ay >= az)
                mz = (~mx) & (~my)
                su = np.zeros(l_vec.shape[:-1], dtype=np.float32)
                sv = np.zeros(l_vec.shape[:-1], dtype=np.float32)
                for cond, fu, fv in [
                    (mx & (l_vec[..., 0] > 0.0), -l_vec[..., 2] / np.maximum(ax, 1e-30), -l_vec[..., 1] / np.maximum(ax, 1e-30)),
                    (mx & (l_vec[..., 0] <= 0.0), l_vec[..., 2] / np.maximum(ax, 1e-30), -l_vec[..., 1] / np.maximum(ax, 1e-30)),
                    (my & (l_vec[..., 1] > 0.0), l_vec[..., 0] / np.maximum(ay, 1e-30), l_vec[..., 2] / np.maximum(ay, 1e-30)),
                    (my & (l_vec[..., 1] <= 0.0), l_vec[..., 0] / np.maximum(ay, 1e-30), -l_vec[..., 2] / np.maximum(ay, 1e-30)),
                    (mz & (l_vec[..., 2] > 0.0), l_vec[..., 0] / np.maximum(az, 1e-30), -l_vec[..., 1] / np.maximum(az, 1e-30)),
                    (mz & (l_vec[..., 2] <= 0.0), -l_vec[..., 0] / np.maximum(az, 1e-30), -l_vec[..., 1] / np.maximum(az, 1e-30)),
                ]:
                    su[cond] = fu[cond]
                    sv[cond] = fv[cond]
                px = (su * np.float32(0.5) + np.float32(0.5)) * fsf
                py = (sv * np.float32(0.5) + np.float32(0.5)) * fsf
                near_edge = (np.abs(px - np.round(px)) < eps) | (np.abs(py - np.round(py)) < eps)
                mask[f] = np.any(near_seam | near_edge, axis=-1)
        masks.append(mask)
    return masks


def parse_ibl_output(raw: bytes) -> dict:
    if len(raw) < 24 or raw[:4] != b"HIBL":
        raise ValueError(f"bad HIBL header ({len(raw)} bytes)")
    face_size, base_size, mip_count, samples, eval_count = struct.unpack_from("<IIIII", raw, 4)
    off = 24

    def read_cubemap(fs: int) -> np.ndarray:
        nonlocal off
        n_f32 = 6 * fs * fs * 3
        n_bytes = n_f32 * 4
        if off + n_bytes > len(raw):
            raise ValueError(f"truncated HIBL cubemap at {off}")
        arr = np.frombuffer(raw, dtype="<f4", count=n_f32, offset=off).reshape((6, fs, fs, 3)).copy()
        off += n_bytes
        return arr

    def read_mip_chain() -> list[np.ndarray]:
        nonlocal off
        chain: list[np.ndarray] = []
        for _ in range(mip_count):
            if off + 4 > len(raw):
                raise ValueError(f"truncated HIBL mip header at {off}")
            (msz,) = struct.unpack_from("<I", raw, off)
            off += 4
            chain.append(read_cubemap(msz))
        return chain

    cm_seq = read_cubemap(face_size)
    cm_par = read_cubemap(face_size)
    sh_bytes = 9 * 3 * 4
    if off + sh_bytes > len(raw):
        raise ValueError("truncated HIBL sh9 coeffs")
    sh = np.frombuffer(raw, dtype="<f4", count=27, offset=off).reshape((9, 3)).copy()
    off += sh_bytes
    ev_bytes = eval_count * 3 * 4
    if off + ev_bytes > len(raw):
        raise ValueError("truncated HIBL eval_sh9 results")
    ev = np.frombuffer(raw, dtype="<f4", count=eval_count * 3, offset=off).reshape((eval_count, 3)).copy()
    off += ev_bytes
    pref_seq = read_mip_chain()
    pref_par = read_mip_chain()
    if off != len(raw):
        raise ValueError(f"trailing bytes in HIBL output: {len(raw) - off}")
    return {
        "face_size": face_size,
        "base_size": base_size,
        "mip_count": mip_count,
        "samples": samples,
        "cm_seq": cm_seq,
        "cm_par": cm_par,
        "sh": sh,
        "eval": ev,
        "pref_seq": pref_seq,
        "pref_par": pref_par,
    }


def decode_with_cli(cli_bin: pathlib.Path, hdr_path: pathlib.Path, work_dir: pathlib.Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".f32", delete=False) as tf:
        out_raw = pathlib.Path(tf.name)
    try:
        proc = subprocess.run([str(cli_bin), "decode", str(hdr_path), str(out_raw)], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"rc={proc.returncode} {proc.stdout.strip()} {proc.stderr.strip()}".strip())
        raw = out_raw.read_bytes()
        if len(raw) < 8:
            raise ValueError(f"truncated output ({len(raw)} bytes)")
        w, h = struct.unpack_from("<II", raw, 0)
        expected = 8 + w * h * 3 * 4
        if w == 0 or h == 0 or len(raw) != expected:
            raise ValueError(f"bad output payload: {w}x{h}, got {len(raw)} bytes, expected {expected}")
        return np.frombuffer(raw, dtype="<f4", offset=8).reshape((h, w, 3)).copy()
    finally:
        if out_raw.exists():
            out_raw.unlink()


def compare_ibl_and_formats(cli_bin: pathlib.Path, ref_dir: pathlib.Path, work_dir: pathlib.Path) -> dict:
    """Independent Python/NumPy differential oracle for IBL baking, par==seq, orientations, old-style RLE, and extreme HDR."""
    results: list[dict] = []
    fails = 0

    def record(name: str, kind: str, ok: bool, max_abs: float | None = None, max_rel: float | None = None, detail: str = "") -> None:
        nonlocal fails
        if not ok:
            fails += 1
        status = "PASS" if ok else "FAIL"
        ma_s = f"{max_abs:.2e}" if max_abs is not None and math.isfinite(max_abs) else "-"
        mr_s = f"{max_rel:.2e}" if max_rel is not None and math.isfinite(max_rel) else "-"
        print(f"  {status} {name:34s} max_abs={ma_s} max_rel={mr_s} {detail}".rstrip())
        rec: dict = {"name": name, "kind": kind, "status": status}
        if max_abs is not None:
            rec["max_abs"] = sanitize_float(max_abs)
        if max_rel is not None:
            rec["max_rel"] = sanitize_float(max_rel)
        if detail:
            rec["detail"] = detail
        results.append(rec)

    # 1. All 4 Radiance [+-]Y [+-]X orientations (canonical flipped pixels per Radiance spec).
    # Note: Blender/OpenImageIO leaves scanline order unflipped and records metadata instead,
    # so canonical pixel flipping is verified against the Radiance spec reference in NumPy.
    base_orient = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0], [8.0, 4.0, 0.0]],
            [[0.5, 1.0, 0.0], [0.0, 0.5, 2.0], [4.0, 0.0, 0.5], [16.0, 8.0, 2.0]],
            [[0.25, 0.5, 1.0], [2.0, 0.25, 0.5], [0.5, 4.0, 0.25], [32.0, 1.0, 0.5]],
        ],
        dtype=np.float32,
    )
    rgbe_orient = encode_rgbe_bytes(base_orient)
    decoded_canonical = decode_rgbe_array(rgbe_orient)
    for y_sign, x_sign in ORIENTATIONS:
        case_name = f"orient_{y_sign}_{x_sign}".replace("+", "pos").replace("-", "neg")
        with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".hdr", delete=False) as tf:
            hp = pathlib.Path(tf.name)
        try:
            header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n{y_sign} {base_orient.shape[0]} {x_sign} {base_orient.shape[1]}\n"
            hp.write_bytes(header.encode("ascii") + rgbe_orient.tobytes())
            got = decode_with_cli(cli_bin, hp, work_dir)
            exp = decoded_canonical.copy()
            if y_sign == "+Y":
                exp = exp[::-1, :, :]
            if x_sign == "-X":
                exp = exp[:, ::-1, :]
            diff = np.abs(got.astype(np.float64) - exp.astype(np.float64))
            ma = float(diff.max())
            ok = bool(np.isfinite(got).all() and got.shape == exp.shape and ma == 0.0)
            record(case_name, "orientation", ok, ma, 0.0, f"{y_sign} {x_sign}")
        except Exception as exc:
            record(case_name, "orientation", False, detail=str(exc))
        finally:
            hp.unlink(missing_ok=True)

    # 2. Old-style RLE (single-byte run + 256-pixel multi-byte run [1,1,1,0],[1,1,1,1]).
    with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".hdr", delete=False) as tf:
        old_hp = pathlib.Path(tf.name)
    try:
        p0 = bytes([128, 0, 0, 129])    # [1.0, 0.0, 0.0]
        p1 = bytes([0, 128, 0, 130])    # [0.0, 2.0, 0.0]
        p2 = bytes([0, 0, 128, 131])    # [0.0, 0.0, 4.0]
        payload = p0 + bytes([1, 1, 1, 0, 1, 1, 1, 1]) + p1 + bytes([1, 1, 1, 3]) + p2
        old_hp.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 262\n" + payload)
        got_old = decode_with_cli(cli_bin, old_hp, work_dir)
        exp_old = np.zeros((1, 262, 3), dtype=np.float32)
        exp_old[0, 0:257] = [1.0, 0.0, 0.0]
        exp_old[0, 257:261] = [0.0, 2.0, 0.0]
        exp_old[0, 261] = [0.0, 0.0, 4.0]
        ma = float(np.abs(got_old.astype(np.float64) - exp_old.astype(np.float64)).max())
        ok = bool(np.isfinite(got_old).all() and got_old.shape == exp_old.shape and ma == 0.0)
        record("old_style_rle_262", "old_rle", ok, ma, 0.0, "multi-byte 256+3 run")
    except Exception as exc:
        record("old_style_rle_262", "old_rle", False, detail=str(exc))
    finally:
        old_hp.unlink(missing_ok=True)

    # 3. IBL differential oracle across const_white, hdr_sun_rle, and extreme_hdr_6500.
    dirs_path = work_dir / "eval_dirs.bin"
    dirs_path.write_bytes(struct.pack("<I", len(EVAL_DIRS)) + EVAL_DIRS.astype("<f4").tobytes())
    ibl_cases = [
        ("const_white.hdr", 8, 8, 3, 16, True, MAX_ABS_SH9, MAX_ABS_PREFILTER),
        ("hdr_sun_rle.hdr", 15, 12, 4, 32, False, MAX_ABS_SH9, MAX_ABS_PREFILTER),
        ("extreme_hdr_6500.hdr", 13, 12, 3, 16, False, MAX_ABS_SH9, MAX_ABS_PREFILTER),
    ]
    for hdr_name, face_size, base_size, mip_count, samples, is_const, sh_tol, pref_tol in ibl_cases:
        stem = hdr_name.removesuffix(".hdr")
        hdr_path = ref_dir / hdr_name
        npy_path = ref_dir / f"{hdr_name}.npy"
        if not hdr_path.is_file() or not npy_path.is_file():
            record(f"ibl_{stem}", "ibl", False, detail=f"missing {hdr_name} or {hdr_name}.npy")
            continue
        with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".hibl", delete=False) as tf:
            out_bin = pathlib.Path(tf.name)
        try:
            proc = subprocess.run(
                [str(cli_bin), "ibl", str(hdr_path), str(face_size), str(base_size), str(mip_count), str(samples), str(dirs_path), str(out_bin)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                record(f"ibl_{stem}", "ibl", False, detail=f"rc={proc.returncode} {proc.stdout.strip()} {proc.stderr.strip()}".strip())
                continue
            got = parse_ibl_output(out_bin.read_bytes())
            src_img = np.load(npy_path)
            is_extreme = float(src_img.max()) > 5000.0

            ref_cm_f32 = np_equirect_to_cubemap_f32(src_img, face_size)
            ref_cm_f64 = np_equirect_to_cubemap(src_img, face_size)
            ref_sh = np_compute_sh9_irradiance(ref_cm_f64)
            ref_eval = np_eval_sh9(ref_sh, EVAL_DIRS)
            # Use f32-matched reference for nearest-neighbor prefilter so 1e-7 ray rounding
            # across discontinuous sun texel boundaries does not mask real bugs or cause false failures.
            # Feed Blood's decoded cubemap (or f32 ref cubemap) to isolate prefilter math from equirect 1-ULP diffs.
            ref_mips = np_prefilter_specular_f32(ref_cm_f32, base_size, mip_count, samples)
            ref_mips_on_got_cm = np_prefilter_specular_f32(got["cm_seq"], base_size, mip_count, samples)

            # Equirect -> cubemap pixel-by-pixel (f32 precision; report f64 reference delta too)
            eq_diff = np.abs(got["cm_seq"].astype(np.float64) - ref_cm_f32.astype(np.float64))
            eq_abs = float(eq_diff.max())
            eq_rel = float((eq_diff / np.maximum(np.abs(ref_cm_f32.astype(np.float64)), 1.0)).max())
            eq_f64_abs = float(np.abs(got["cm_seq"].astype(np.float64) - ref_cm_f64.astype(np.float64)).max())
            if is_const:
                eq_ok = bool(np.isfinite(got["cm_seq"]).all() and eq_abs < MAX_ABS_EQUIRECT)
            elif is_extreme:
                eq_peak_rel = eq_abs / max(float(src_img.max()), 1.0)
                eq_ok = bool(np.isfinite(got["cm_seq"]).all() and eq_rel < 5e-5 and eq_peak_rel < 1e-5)
            else:
                # For 120-nit sun, 1-ULP atan2/acos drift is ~6e-5 abs (~3e-6 rel).
                eq_ok = bool(np.isfinite(got["cm_seq"]).all() and eq_rel < 1e-5 and eq_abs < 1e-4)
            record(f"equirect_{stem}", "equirect", eq_ok, eq_abs, eq_rel, f"6x{face_size}x{face_size} f64_abs={eq_f64_abs:.2e}")

            # Equirect par == seq bit-exact (uint32 bit equality catches -0.0 and NaN payloads)
            eq_par_ok = bool(np.array_equal(got["cm_seq"].view(np.uint32), got["cm_par"].view(np.uint32)))
            eq_par_diff = float(np.abs(got["cm_seq"].astype(np.float64) - got["cm_par"].astype(np.float64)).max())
            record(f"equirect_par_eq_seq_{stem}", "par_eq_seq", eq_par_ok, eq_par_diff, 0.0, "bit-exact uint32")

            # SH9 coefficients (vs f64 reference)
            sh_diff = np.abs(got["sh"].astype(np.float64) - ref_sh.astype(np.float64))
            sh_abs = float(sh_diff.max())
            sh_rel = float((sh_diff / np.maximum(np.abs(ref_sh.astype(np.float64)), 1.0)).max())
            # Extreme HDR (6500+) accumulates ~10^3-scale float32 sums; enforce strict 1e-4 abs on standard HDR and 1e-4 rel on extreme.
            sh_ok = bool(np.isfinite(got["sh"]).all() and (sh_abs < sh_tol if not is_extreme else sh_rel < 1e-4))
            record(f"sh9_coeffs_{stem}", "sh9", sh_ok, sh_abs, sh_rel, "9x3 coeffs vs f64")

            # eval_sh9 across test directions (vs f64 reference)
            ev_diff = np.abs(got["eval"].astype(np.float64) - ref_eval.astype(np.float64))
            ev_abs = float(ev_diff.max())
            ev_rel = float((ev_diff / np.maximum(np.abs(ref_eval.astype(np.float64)), 1.0)).max())
            ev_ok = bool(np.isfinite(got["eval"]).all() and (ev_abs < sh_tol if not is_extreme else ev_rel < 1e-4))
            if is_const:
                const_err = float(np.abs(got["eval"].astype(np.float64) - 1.0).max())
                ev_ok = ev_ok and const_err <= CONST_SKY_TOL
                record(f"eval_sh9_{stem}", "eval_sh9", ev_ok, ev_abs, ev_rel, f"const_sky_err={const_err:.2e}")
            else:
                record(f"eval_sh9_{stem}", "eval_sh9", ev_ok, ev_abs, ev_rel, f"{len(EVAL_DIRS)} dirs vs f64")

            # Prefilter specular across all mip levels.
            # Interior pixels (no ray within 1e-4 of a discontinuous nearest-neighbor cube seam/texel edge)
            # must match strictly (< 1e-4 abs for standard HDR, < 1e-4 rel for extreme 6500-nit HDR).
            boundary_masks = np_prefilter_boundary_mask(face_size, base_size, mip_count, samples)
            pref_interior_abs = 0.0
            pref_interior_rel = 0.0
            pref_all_abs = 0.0
            pref_seam_pixels = 0
            pref_finite = True
            pref_par_ok = True
            pref_par_diff = 0.0
            for m_idx, (ref_m, ref_m_cm, bmask) in enumerate(zip(ref_mips, ref_mips_on_got_cm, boundary_masks)):
                gm = got["pref_seq"][m_idx]
                gp = got["pref_par"][m_idx]
                if gm.shape != ref_m.shape or gp.shape != ref_m.shape:
                    pref_finite = False
                    pref_par_ok = False
                    break
                pref_finite = pref_finite and bool(np.isfinite(gm).all())
                md = np.abs(gm.astype(np.float64) - ref_m_cm.astype(np.float64))
                mr = md / np.maximum(np.abs(ref_m_cm.astype(np.float64)), 1.0)
                pref_all_abs = max(pref_all_abs, float(md.max()))
                interior = ~bmask
                if np.any(interior):
                    pref_interior_abs = max(pref_interior_abs, float(md[interior].max()))
                    pref_interior_rel = max(pref_interior_rel, float(mr[interior].max()))
                seam_diff = (md >= pref_tol) & bmask[..., None] if not is_extreme else (mr >= 1e-4) & bmask[..., None]
                pref_seam_pixels += int(np.any(seam_diff, axis=-1).sum())
                pref_par_ok = pref_par_ok and bool(np.array_equal(gm.view(np.uint32), gp.view(np.uint32)))
                pref_par_diff = max(pref_par_diff, float(np.abs(gm.astype(np.float64) - gp.astype(np.float64)).max()))
            pref_ok = pref_finite and (pref_interior_abs < pref_tol if not is_extreme else pref_interior_rel < 1e-4)
            record(
                f"prefilter_{stem}",
                "prefilter",
                pref_ok,
                pref_interior_abs,
                pref_interior_rel,
                f"{mip_count} mips x {samples} smp seam_px={pref_seam_pixels} all_abs={pref_all_abs:.2e}",
            )
            record(f"prefilter_par_eq_seq_{stem}", "par_eq_seq", pref_par_ok, pref_par_diff, 0.0, "bit-exact uint32")
        except Exception as exc:
            record(f"ibl_{stem}", "ibl", False, detail=str(exc))
        finally:
            out_bin.unlink(missing_ok=True)
    dirs_path.unlink(missing_ok=True)

    total = len(results)
    passed = total - fails
    return {
        "name": "ibl_and_format_oracle",
        "status": "PASS" if total > 0 and fails == 0 else "FAIL",
        "total": total,
        "passed": passed,
        "failed": fails,
        "skipped": 0,
        "false_accepts": 0,
        "tolerance_equirect_max_abs": MAX_ABS_EQUIRECT,
        "tolerance_sh9_max_abs": MAX_ABS_SH9,
        "tolerance_prefilter_max_abs": MAX_ABS_PREFILTER,
        "tolerance_const_sky": CONST_SKY_TOL,
        "cases": results,
    }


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

    p_ibl = sub.add_parser("ibl", help="Run independent NumPy IBL, par==seq, orientation, and old-RLE differential oracle")
    p_ibl.add_argument("--cli", type=pathlib.Path, required=True, help="Path to compiled hdr_oracle_cli binary")
    p_ibl.add_argument("--work-dir", type=pathlib.Path, required=True, help="Scratch working directory")
    p_ibl.add_argument("--ref-dir", type=pathlib.Path, default=None, help="Reference directory (defaults to <work-dir>/ref)")
    p_ibl.add_argument("--report", type=pathlib.Path, default=None, help="Write suite JSON report to path")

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
    if args.command == "ibl":
        suite = compare_ibl_and_formats(args.cli.resolve(), ref_dir.resolve(), args.work_dir.resolve())
        write_outputs(suite, args.report, None)
        return 0 if suite["status"] == "PASS" and suite["total"] > 0 else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
