# hdr

[![CI](https://github.com/TON14/blood-hdr/actions/workflows/ci.yml/badge.svg)](https://github.com/TON14/blood-hdr/actions/workflows/ci.yml)
[![Conformance](https://github.com/TON14/blood-hdr/actions/workflows/conformance.yml/badge.svg)](https://github.com/TON14/blood-hdr/actions/workflows/conformance.yml)

Pure-Blood, zero-FFI, zero-`unsafe` **Radiance `.hdr` (RGBE)** decoder/encoder and **IBL baking** library (`namespace hdr`, `caps: []`).

## Features

- Radiance `.hdr` (`FORMAT=32-bit_rle_rgbe`) decoder & encoder:
  - New-style adaptive per-channel RLE scanlines, old-style RLE, and flat uncompressed scanlines.
  - All 4 `[+-]Y H [+-]X W` orientations and `EXPOSURE=` scaling.
  - Overflow-free dimension and pixel-count limit guards (`Limits`).
- Pure-Blood IBL baking (right-handed Y-up matching glTF 2.0 & `pkg/math`):
  - `equirect_to_cubemap` (6 faces, bilinear equirect sampling).
  - `compute_sh9_irradiance` & `eval_sh9` (order-2 Ramamoorthi-Hanrahan spherical harmonics).
  - `prefilter_specular` (GGX importance-sampled cubemap mip chain).

## Verification

- **CI (`.github/workflows/ci.yml`)**: `blood check`, `blood lint` (`{"lexicon": true}`), `blood test` (`4 / 4 PASS`), and a `wasm32-unknown-unknown --emit cdylib --release --opt z` smoke build (`conformance/wasm_smoke/`) verified to have **0 WASM imports** and export `hdr_smoke_probe` (`84919 B` / `82.9 KiB` raw, `44149 B` / `43.1 KiB` gzip-9).
- **Conformance (`.github/workflows/conformance.yml`)**: Differential oracle against **Blender 5.1.2** (OpenImageIO) generated and checked from scratch on every run with pinned SHA256-verified toolchains (`conformance/pinned-commits.json`):
  - `0.00e+00` bit-exact float32 parity across `const_white.hdr`, `hdr_sun_rle.hdr`, `hdr_sun_flat.hdr`, `blender_written.hdr`, and `tiny_4x1.hdr`, plus encode round-trip back into Blender (`blender_rt_sun`, `0.00e+00`).

### Why these checks exist

- Unit tests catch internal regressions quickly, while the Blender/OpenImageIO differential oracle validates wire-format interoperability against an independent production decoder/encoder (including a Blender-written `.hdr` and a round-trip back into Blender).
- The WASM smoke build enforces that the library stays pure-Blood and host-free (`0` imports) when embedded in sandboxed or browser targets.

### Local reproduction

Requires `blood` (`0.0.25`), `blender` (`5.1.2`), Python 3 with `numpy`, and `clang`.

```sh
blood check && blood lint && blood test
python3 conformance/run.py --report conformance-report.json
```

Pass `--blender /path/to/blender` (or set `BLENDER`) to select a specific Blender binary, or `--ref-dir /path/to/ref` to compare against pre-generated `.hdr`/`.npy` references.

### Scope and limitations

- The differential oracle covers a synthetic 5-file `.hdr` corpus and one RLE encode round-trip back into Blender OpenImageIO; it does not yet include a real-world camera/HDRI photo corpus.
- Negative/malformed header rejection (bad magic, missing `FORMAT=`, `EXPOSURE=` overflow/underflow, huge dimension bombs), old-style multi-byte RLE, orientation flips, and IBL baking math (`equirect_to_cubemap`, `compute_sh9_irradiance`, `eval_sh9`, `prefilter_specular`) are verified in `hdr_tests.blood` rather than against an external rendering oracle such as Cycles.

## License

MIT
