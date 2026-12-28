#!/usr/bin/env python3
"""Verify that a WebAssembly binary is valid and contains zero imports."""

from __future__ import annotations

import argparse
import gzip
import pathlib
import struct
import sys

WASM_MAGIC = b"\x00asm"
WASM_VERSION = 1
SECTION_IMPORT = 2
SECTION_EXPORT = 7
SECTION_CODE = 10
MAX_VALID_SECTION_ID = 13
MAX_EXPORT_KIND = 4


class WasmError(ValueError):
    """Raised when a WASM binary is malformed."""


def read_uleb128(data: bytes, offset: int, limit: int) -> tuple[int, int]:
    """Decode an unsigned 32-bit LEB128 integer within data[offset:limit]."""
    value = 0
    shift = 0
    for idx in range(5):
        if offset >= limit:
            raise WasmError(f"truncated ULEB128 at byte {offset}")
        byte = data[offset]
        offset += 1
        if idx == 4 and (byte & 0xF0) != 0:
            raise WasmError(f"ULEB128 u32 overflow at byte {offset - 1}")
        value |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return value, offset
        shift += 7
    raise WasmError(f"ULEB128 exceeds 5 bytes near byte {offset}")


def read_name(data: bytes, offset: int, limit: int) -> tuple[str, int]:
    length, offset = read_uleb128(data, offset, limit)
    end = offset + length
    if end > limit:
        raise WasmError(f"truncated name at byte {offset} (need {length} bytes)")
    raw = data[offset:end]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WasmError(f"invalid UTF-8 name at byte {offset}: {exc}") from exc
    return text, end


def describe_imports(payload: bytes, count: int) -> list[str]:
    """Best-effort decode of import (module, field) pairs for diagnostics."""
    names: list[str] = []
    pos = 0
    limit = len(payload)
    try:
        _, pos = read_uleb128(payload, pos, limit)
        for _ in range(count):
            mod, pos = read_name(payload, pos, limit)
            field, pos = read_name(payload, pos, limit)
            names.append(f"{mod}.{field}")
            if pos >= limit:
                break
            kind = payload[pos]
            pos += 1
            if kind == 0x00:  # func typeidx
                _, pos = read_uleb128(payload, pos, limit)
            elif kind == 0x01:  # table
                if pos >= limit:
                    break
                pos += 1
                flags, pos = read_uleb128(payload, pos, limit)
                _, pos = read_uleb128(payload, pos, limit)
                if flags & 0x01:
                    _, pos = read_uleb128(payload, pos, limit)
            elif kind == 0x02:  # mem
                flags, pos = read_uleb128(payload, pos, limit)
                _, pos = read_uleb128(payload, pos, limit)
                if flags & 0x01:
                    _, pos = read_uleb128(payload, pos, limit)
            elif kind == 0x03:  # global
                if pos + 2 > limit:
                    break
                pos += 2
            elif kind == 0x04:  # tag
                if pos >= limit:
                    break
                pos += 1
                _, pos = read_uleb128(payload, pos, limit)
            else:
                break
    except WasmError:
        pass
    return names


def parse_exports(payload: bytes) -> list[tuple[str, int]]:
    """Strictly parse a WASM Export section (id=7) and return (name, kind) pairs."""
    limit = len(payload)
    if limit == 0:
        raise WasmError("empty Export section payload (missing count)")
    count, pos = read_uleb128(payload, 0, limit)
    exports: list[tuple[str, int]] = []
    for _ in range(count):
        name, pos = read_name(payload, pos, limit)
        if pos >= limit:
            raise WasmError(f"truncated export descriptor for {name!r}")
        kind = payload[pos]
        pos += 1
        if kind > MAX_EXPORT_KIND:
            raise WasmError(f"invalid export kind {kind} for {name!r}")
        _, pos = read_uleb128(payload, pos, limit)
        exports.append((name, kind))
    if pos != limit:
        raise WasmError(f"trailing bytes in Export section ({limit - pos} unexpected byte(s))")
    return exports


def check_wasm(
    path: pathlib.Path, required_exports: list[str]
) -> tuple[int, int, int, list[str], list[str]]:
    data = path.read_bytes()
    total_len = len(data)
    if total_len < 8:
        raise WasmError(f"file too small ({total_len} bytes; minimum 8)")
    if data[:4] != WASM_MAGIC:
        raise WasmError(f"bad WASM magic {data[:4]!r}")
    (version,) = struct.unpack_from("<I", data, 4)
    if version != WASM_VERSION:
        raise WasmError(f"unsupported WASM version {version} (expected {WASM_VERSION})")

    offset = 8
    seen_import = False
    seen_export = False
    seen_code_section = False
    seen_code = False
    import_count = 0
    import_names: list[str] = []
    exports: dict[str, int] = {}

    while offset < total_len:
        sec_id = data[offset]
        offset += 1
        if sec_id > MAX_VALID_SECTION_ID:
            raise WasmError(f"invalid WASM section id {sec_id} at byte {offset - 1}")
        sec_size, offset = read_uleb128(data, offset, total_len)
        sec_end = offset + sec_size
        if sec_end > total_len:
            raise WasmError(
                f"section {sec_id} overruns EOF (offset={offset}, size={sec_size}, file={total_len})"
            )
        if sec_id == SECTION_IMPORT:
            if seen_import:
                raise WasmError("duplicate Import section (id=2)")
            seen_import = True
            if sec_size == 0:
                raise WasmError("empty Import section payload (missing count)")
            import_count, pos = read_uleb128(data, offset, sec_end)
            if import_count == 0:
                if pos != sec_end:
                    raise WasmError(
                        f"trailing bytes in Import section after count=0 ({sec_end - pos} unexpected byte(s))"
                    )
            else:
                import_names = describe_imports(data[offset:sec_end], import_count)
        elif sec_id == SECTION_EXPORT:
            if seen_export:
                raise WasmError("duplicate Export section (id=7)")
            seen_export = True
            for name, kind in parse_exports(data[offset:sec_end]):
                if name in exports:
                    raise WasmError(f"duplicate export name {name!r}")
                exports[name] = kind
        elif sec_id == SECTION_CODE:
            if seen_code_section:
                raise WasmError("duplicate Code section (id=10)")
            seen_code_section = True
            if sec_size == 0:
                raise WasmError("empty Code section payload (missing count)")
            code_count, _ = read_uleb128(data, offset, sec_end)
            if code_count > 0:
                seen_code = True
        offset = sec_end

    if offset != total_len:
        raise WasmError(f"trailing bytes after final section (offset={offset}, file={total_len})")

    missing_exports: list[str] = []
    for req in required_exports:
        if req not in exports:
            missing_exports.append(req)
        elif exports[req] != 0x00:
            raise WasmError(f"required export {req!r} is not a function (kind={exports[req]})")
        elif not seen_code:
            raise WasmError(f"function export {req!r} present without a non-empty Code section")

    gzip_size = len(gzip.compress(data, compresslevel=9, mtime=0))
    return import_count, total_len, gzip_size, import_names, missing_exports


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Verify WASM binary validity, zero imports, and required exports")
    parser.add_argument("wasm", type=pathlib.Path, help="Path to .wasm binary")
    parser.add_argument(
        "--require-export",
        action="append",
        default=[],
        metavar="NAME",
        help="Require exact exported symbol name (repeatable)",
    )
    args = parser.parse_args(argv[1:])
    path = args.wasm
    if not path.is_file():
        print(f"FAIL {path}: file not found", file=sys.stderr)
        return 1
    try:
        import_count, raw_size, gzip_size, import_names, missing_exports = check_wasm(
            path, args.require_export
        )
    except WasmError as exc:
        print(f"FAIL {path}: invalid WASM: {exc}", file=sys.stderr)
        return 1

    raw_kib = raw_size / 1024.0
    gz_kib = gzip_size / 1024.0
    if import_count != 0:
        detail = ", ".join(import_names) if import_names else "<unparsed>"
        print(
            f"FAIL {path}: expected 0 imports, found {import_count} ({detail}); "
            f"raw={raw_size} B ({raw_kib:.1f} KiB), gzip-9={gzip_size} B ({gz_kib:.1f} KiB)",
            file=sys.stderr,
        )
        return 1

    if missing_exports:
        print(
            f"FAIL {path}: missing required export(s): {', '.join(missing_exports)}; "
            f"raw={raw_size} B ({raw_kib:.1f} KiB), gzip-9={gzip_size} B ({gz_kib:.1f} KiB)",
            file=sys.stderr,
        )
        return 1

    export_note = (
        f", verified exports=[{', '.join(args.require_export)}]" if args.require_export else ""
    )
    print(
        f"OK {path}: 0 imports{export_note}, raw={raw_size} B ({raw_kib:.1f} KiB), "
        f"gzip-9={gzip_size} B ({gz_kib:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
