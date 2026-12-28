#!/usr/bin/env python3
"""Run blood-hdr differential conformance against Blender/OpenImageIO."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

CONFORMANCE_DIR = pathlib.Path(__file__).resolve().parent
PINNED_PATH = CONFORMANCE_DIR / "pinned-commits.json"
ORACLE_SCRIPT = CONFORMANCE_DIR / "hdr_oracle" / "oracle.py"
CLI_TEMPLATE_DIR = CONFORMANCE_DIR / "hdr_oracle" / "cli"

EXCLUDED_DIRS = {".git", "conformance", "bench", ".github", ".blood-cache", ".blood", "target", "__pycache__"}
EXCLUDED_SUFFIXES = {".wasm", ".o", ".so", ".dylib", ".a", ".pyc"}
EXCLUDED_NAMES = {"conformance-report.json", "package.lock"}


def capture_version(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"command failed ({' '.join(cmd)}): {detail}")
    first = (res.stdout or res.stderr).strip().splitlines()
    return first[0] if first else "unknown"


def capture_commit(repo_root: pathlib.Path) -> str:
    res = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        return "unknown"
    return res.stdout.strip() or "unknown"


def resolve_executable(raw: str) -> str:
    if os.sep in raw or (os.altsep and os.altsep in raw):
        return os.path.abspath(raw)
    found = shutil.which(raw)
    return os.path.abspath(found) if found else raw


def stage_hdr_sources(
    repo_root: pathlib.Path,
    dst_dir: pathlib.Path,
    exclude_dirs: set[pathlib.Path] | None = None,
    exclude_files: set[pathlib.Path] | None = None,
) -> None:
    repo_resolved = repo_root.resolve()
    dst_resolved = dst_dir.resolve()
    pruned_dirs = {dst_resolved}
    if exclude_dirs:
        pruned_dirs.update(p.resolve() for p in exclude_dirs)
    pruned_files = {p.resolve() for p in exclude_files} if exclude_files else set()

    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(repo_resolved):
        root_path = pathlib.Path(root)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in EXCLUDED_DIRS and (root_path / d).resolve() not in pruned_dirs
        ]
        rel_root = root_path.relative_to(repo_resolved)
        for filename in sorted(files):
            if filename in EXCLUDED_NAMES or filename.endswith("_bench.blood"):
                continue
            src = root_path / filename
            if src.suffix in EXCLUDED_SUFFIXES or src.resolve() in pruned_files:
                continue
            target = dst_dir / rel_root / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel_root == pathlib.Path(".") and filename == "package.blood":
                # `toolchain` is root-only in Blood manifests; strip it when staging as a workspace member.
                text = src.read_text(encoding="utf-8")
                text = re.sub(r'(?m)^[ \t]*toolchain[ \t]*:[ \t]*"[^"]*"[ \t]*,?[ \t]*\r?\n?', "", text)
                target.write_text(text, encoding="utf-8")
            else:
                shutil.copy2(src, target)


def build_oracle_cli(
    repo_root: pathlib.Path,
    work_dir: pathlib.Path,
    blood_bin: str,
    exclude_files: set[pathlib.Path] | None = None,
) -> pathlib.Path:
    ws_dir = work_dir / "build_ws"
    hdr_dir = ws_dir / "hdr"
    cli_dir = ws_dir / "cli"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    stage_hdr_sources(
        repo_root,
        hdr_dir,
        exclude_dirs={work_dir.resolve(), ws_dir.resolve(), hdr_dir.resolve()},
        exclude_files=exclude_files,
    )
    root_lock = repo_root / "package.lock"
    if root_lock.is_file():
        shutil.copy2(root_lock, ws_dir / "package.lock")
    shutil.copytree(CLI_TEMPLATE_DIR, cli_dir)
    (ws_dir / "workspace.blood").write_text('Workspace {\n    members: ["cli", "hdr"]\n}\n', encoding="utf-8")

    out_bin = work_dir / "hdr_oracle_cli"
    print(f"Fetching locked dependencies for {ws_dir}...")
    fetch = subprocess.run(
        [blood_bin, "pkg", "fetch"],
        cwd=ws_dir,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if fetch.returncode != 0:
        raise RuntimeError(
            f"blood pkg fetch failed (rc={fetch.returncode}):\n{fetch.stdout}\n{fetch.stderr}"
        )

    print(f"Building hdr_oracle_cli from live sources in {repo_root}...")
    res = subprocess.run(
        [blood_bin, "build", "hdr_oracle_cli.main", "--release", "-o", str(out_bin)],
        cwd=ws_dir,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"blood build failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
        )
    if not out_bin.is_file():
        raise RuntimeError(f"blood build succeeded but binary missing: {out_bin}")
    return out_bin


def build_markdown_summary(report: dict, suites: list[dict]) -> str:
    totals = report["totals"]
    lines = [
        f"## blood-hdr Conformance: {report['overall_status']}",
        "",
        f"- **Commit:** `{report['commit']}`",
        f"- **Blood:** `{report['blood_version']}`",
        f"- **Blender:** `{report['blender_version']}`",
        f"- **Reference mode:** `{report['ref_mode']}`",
        f"- **Totals:** {totals['passed']}/{totals['total']} passed, {totals['failed']} failed, {totals['skipped']} skipped, {totals['false_accepts']} false accepts",
        "",
    ]
    for suite in suites:
        if suite["name"] == "hdr_oracle":
            lines.append(f"### hdr_oracle (tolerance: `max_rel <= {suite['tolerance_max_rel']:.0e}`)")
        else:
            lines.append(
                f"### {suite['name']} (const_white: equirect `< {suite['tolerance_equirect_max_abs']:.0e}`, sky `1.0 ± {suite['tolerance_const_sky']:.0e}`, prefilter unmasked `< {suite['tolerance_prefilter_max_abs']:.0e}`; "
                f"standard/extreme HDR: SH9 `< {suite['tolerance_sh9_max_abs']:.0e}` abs/rel, prefilter interior `< {suite['tolerance_prefilter_max_abs']:.0e}` abs/rel with seam `<= 1%` peak, `par == seq` bit-exact uint32)"
            )
        lines.extend(
            [
                "",
                "| Case | Kind | Size | max_abs | max_rel | Status | Detail |",
                "| --- | --- | --- | ---: | ---: | --- | --- |",
            ]
        )
        for case in suite["cases"]:
            dims = f"{case['width']}x{case['height']}" if "width" in case else "-"
            max_abs = f"{case['max_abs']:.2e}" if case.get("max_abs") is not None else ("non-finite" if "max_abs" in case else "-")
            max_rel = f"{case['max_rel']:.2e}" if case.get("max_rel") is not None else ("non-finite" if "max_rel" in case else "-")
            detail = str(case.get("error") or case.get("detail") or "").replace("|", "\\|").replace("\n", " ") or "-"
            lines.append(
                f"| `{case['name']}` | {case.get('kind', '-')} | {dims} | {max_abs} | {max_rel} | {case['status']} | {detail} |"
            )
        lines.append("")
    lines.append(
        "> Scope note: covers Blender/OpenImageIO `.hdr` decode & round-trip (including extreme HDR > 5000.0), "
        "all 4 Radiance `[+-]Y [+-]X` orientations, old-style multi-byte RLE, and the independent Python/NumPy IBL + `par == seq` oracle. "
        "Negative/malformed header rejection and property/budget checks live in `hdr_tests.blood`."
    )
    return "\n".join(lines) + "\n"


def execute(args: argparse.Namespace, work_dir: pathlib.Path) -> int:
    pinned = json.loads(PINNED_PATH.read_text(encoding="utf-8"))
    repo_root = args.repo_root.resolve()
    if work_dir.resolve() == repo_root:
        raise ValueError(f"--work-dir must not equal --repo-root ({repo_root})")
    blood_bin = resolve_executable(args.blood)
    blender_bin = resolve_executable(args.blender)

    blood_version = capture_version([blood_bin, "--version"])
    blender_version = capture_version([blender_bin, "--version"])
    commit = capture_commit(repo_root)

    exclude_files: set[pathlib.Path] = set()
    if args.report is not None:
        exclude_files.add(args.report.resolve())
    if args.summary is not None:
        exclude_files.add(args.summary.resolve())

    cli_bin = build_oracle_cli(repo_root, work_dir, blood_bin, exclude_files=exclude_files)

    if args.ref_dir is not None:
        ref_dir = args.ref_dir.resolve()
        ref_mode = "external"
        print(f"Using existing reference directory: {ref_dir}")
    else:
        ref_dir = work_dir / "ref"
        ref_mode = "generated"
        print(f"Generating Blender reference corpus in {ref_dir}...")
        gen = subprocess.run(
            [sys.executable, str(ORACLE_SCRIPT), "generate", "--work-dir", str(work_dir), "--ref-dir", str(ref_dir), "--blender", blender_bin],
            text=True,
            timeout=300,
        )
        if gen.returncode != 0:
            raise RuntimeError(f"oracle generate failed (rc={gen.returncode})")

    suite_report_path = work_dir / "hdr_oracle_suite.json"
    suite_report_path.unlink(missing_ok=True)
    print("Running differential comparison against Blender OpenImageIO...")
    cmp_proc = subprocess.run(
        [
            sys.executable,
            str(ORACLE_SCRIPT),
            "compare",
            "--cli",
            str(cli_bin),
            "--work-dir",
            str(work_dir),
            "--ref-dir",
            str(ref_dir),
            "--blender",
            blender_bin,
            "--report",
            str(suite_report_path),
        ],
        text=True,
        timeout=300,
    )
    if not suite_report_path.is_file():
        raise RuntimeError(f"oracle compare did not emit suite report (rc={cmp_proc.returncode})")

    ibl_report_path = work_dir / "ibl_oracle_suite.json"
    ibl_report_path.unlink(missing_ok=True)
    print("Running independent Python/NumPy IBL, par==seq, orientation, and old-RLE oracle...")
    ibl_proc = subprocess.run(
        [
            sys.executable,
            str(ORACLE_SCRIPT),
            "ibl",
            "--cli",
            str(cli_bin),
            "--work-dir",
            str(work_dir),
            "--ref-dir",
            str(ref_dir),
            "--report",
            str(ibl_report_path),
        ],
        text=True,
        timeout=300,
    )
    if not ibl_report_path.is_file():
        raise RuntimeError(f"oracle ibl did not emit suite report (rc={ibl_proc.returncode})")

    suite = json.loads(suite_report_path.read_text(encoding="utf-8"))
    ibl_suite = json.loads(ibl_report_path.read_text(encoding="utf-8"))
    suites = [suite, ibl_suite]
    totals = {
        "total": sum(int(s["total"]) for s in suites),
        "passed": sum(int(s["passed"]) for s in suites),
        "failed": sum(int(s["failed"]) for s in suites),
        "skipped": sum(int(s["skipped"]) for s in suites),
        "false_accepts": sum(int(s["false_accepts"]) for s in suites),
    }
    overall_ok = (
        cmp_proc.returncode == 0
        and ibl_proc.returncode == 0
        and all(s["status"] == "PASS" for s in suites)
        and totals["total"] > 0
        and totals["failed"] == 0
        and totals["skipped"] == 0
        and totals["false_accepts"] == 0
    )
    report = {
        "schema_version": 1,
        "repo": "TON14/blood-hdr",
        "commit": commit,
        "blood_version": blood_version,
        "blender_version": blender_version,
        "pinned_commits": pinned,
        "ref_mode": ref_mode,
        "suites": suites,
        "totals": totals,
        "overall_status": "PASS" if overall_ok else "FAIL",
    }

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote report: {args.report}")
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(build_markdown_summary(report, suites), encoding="utf-8")
        print(f"Wrote summary: {args.summary}")

    return 0 if overall_ok else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_blender = os.environ.get("BLENDER") or shutil.which("blender") or "blender"
    default_blood = shutil.which("blood") or "blood"
    parser = argparse.ArgumentParser(description="Orchestrate blood-hdr conformance suite")
    parser.add_argument("--repo-root", type=pathlib.Path, default=CONFORMANCE_DIR.parent, help="Path to blood-hdr repository root")
    parser.add_argument("--blender", default=default_blender, help="Path to Blender binary (defaults to $BLENDER or blender on PATH)")
    parser.add_argument("--blood", default=default_blood, help="Path to Blood CLI binary (defaults to blood on PATH)")
    parser.add_argument("--ref-dir", type=pathlib.Path, default=None, help="Reuse an existing read-only reference directory")
    parser.add_argument("--work-dir", type=pathlib.Path, default=None, help="Persistent scratch directory (defaults to a temp dir)")
    parser.add_argument("--report", type=pathlib.Path, default=None, help="Output path for conformance-report.json")
    parser.add_argument("--summary", type=pathlib.Path, default=None, help="Output path for Markdown summary")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        return execute(args, work_dir)
    with tempfile.TemporaryDirectory(prefix="blood-hdr-conf-") as tmp:
        return execute(args, pathlib.Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
