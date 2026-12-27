# hdr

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

## Verification (`v0.1.0`)

- `blood check`: 0 errors | `blood lint` (`{"lexicon": true}`): 0 findings | `blood test`: 3 / 3 PASS
- Differential oracle vs **Blender 5.1.2** (OpenImageIO): `0.00e+00` bit-exact float32 parity across `const_white.hdr`, `hdr_sun_rle.hdr`, `hdr_sun_flat.hdr`, `blender_written.hdr`, `tiny_4x1.hdr`, and encode round-trip back into Blender (`0.00e+00`).

## License

MIT
