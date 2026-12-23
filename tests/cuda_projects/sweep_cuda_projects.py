#!/usr/bin/env python3
"""Build and run every CUDA-project fixture with failure classification."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any


CLASSIFICATIONS = {
    "pass",
    "prerequisite_skip",
    "compile_error",
    "link_error",
    "unsupported_kernel",
    "numerical_failure",
    "crash",
    "timeout",
    "runtime_error",
}


def classify(returncode: int, output: str, timed_out: bool = False) -> str:
    text = output.lower()
    if timed_out:
        return "timeout"
    if "registered kernel missing metallib" in text or "missing metallib" in text:
        return "unsupported_kernel"
    if (
        "undefined symbols for architecture" in text
        or "linker command failed" in text
        or "ld: " in text and "error" in text
    ):
        return "link_error"
    if (
        "error generated when compiling for" in text
        or "clang: error:" in text
        or "fatal error:" in text
        or "compilation failed" in text
    ):
        return "compile_error"
    if (
        "numerically wrong" in text
        or "mismatch" in text
        or "max error" in text
        or "fail:" in text
    ):
        return "numerical_failure"
    if returncode < 0 or returncode in (134, 137, 139) or "abort trap" in text:
        return "crash"
    if returncode == 77 or "skip:" in text:
        return "prerequisite_skip"
    if returncode == 0:
        return "pass"
    return "runtime_error"


def native_compile_args(project_env: dict[str, str]) -> list[str]:
    """cumetalc flags for a fixture's declared runtime-mode environment.

    A JIT build picks its FP64 mode up from CUMETAL_FP64_MODE at launch; a
    native AOT executable is lowered once by cumetalc, so the same contract
    has to be a compiler flag. Without it the fixture silently runs in the
    default mode and fails (or, worse, passes) for the wrong reason.
    """
    mode = project_env.get("CUMETAL_FP64_MODE")
    return [f"--fp64={mode}"] if mode else []


def self_test() -> int:
    if native_compile_args({"CUMETAL_FP64_MODE": "ieee64"}) != ["--fp64=ieee64"] or (
        native_compile_args({"CUMETAL_PTX_BACKEND": "cumetal-ir"}) != []
    ):
        print("native compile flag translation is wrong", file=sys.stderr)
        return 1
    cases = [
        (0, "PASS", False, "pass"),
        (77, "SKIP: clang++ not found", False, "prerequisite_skip"),
        (77, "registered kernel missing metallib", False, "unsupported_kernel"),
        (1, "clang: error: unsupported option", False, "compile_error"),
        (1, "Undefined symbols for architecture arm64", False, "link_error"),
        (77, "FAIL: mismatch at 7", False, "numerical_failure"),
        (139, "Segmentation fault: 11", False, "crash"),
        (1, "", True, "timeout"),
        (2, "unexpected exit", False, "runtime_error"),
    ]
    for returncode, output, timed_out, expected in cases:
        actual = classify(returncode, output, timed_out)
        if actual != expected:
            print(
                f"classification mismatch: expected {expected}, got {actual}",
                file=sys.stderr,
            )
            return 1
    print("CUDA-project sweep classifier tests passed")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--cumetalc",
        type=Path,
        help="cumetalc executable (required for the native-aot backend)",
    )
    parser.add_argument("--project", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--backend", choices=("legacy", "cumetal-ir", "native-aot"), default="legacy"
    )
    parser.add_argument(
        "--require-all-pass",
        action="store_true",
        help="fail unless every selected project executes and passes",
    )
    parser.add_argument(
        "--fail-on",
        action="append",
        default=[],
        choices=sorted(CLASSIFICATIONS - {"pass"}),
        help="return nonzero if this classification is observed",
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--check-manifest",
        action="store_true",
        help="validate the manifest against the tree without compiling anything",
    )
    return parser.parse_args()


def load_manifest(path: Path, fixtures_root: Path) -> list[dict[str, str]]:
    try:
        document: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
    projects = document.get("projects") if isinstance(document, dict) else None
    if not isinstance(projects, list) or not projects:
        raise ValueError("manifest must contain a non-empty projects array")

    required = {"name", "subdir", "source", "binary", "harness"}
    normalized: list[dict[str, str]] = []
    names: set[str] = set()
    sources: set[Path] = set()
    for index, raw in enumerate(projects):
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise ValueError(f"manifest project {index} is missing required fields")
        project = {key: str(raw[key]) for key in required}
        if "expect_pattern" in raw:
            project["expect_pattern"] = str(raw["expect_pattern"])
        # A project may be enrolled for a subset of backends while another
        # frontend still lacks a construct it uses; the sweep reports the skip
        # instead of silently counting the project as covered.
        if "backends" in raw:
            backends = raw["backends"]
            if not isinstance(backends, list) or not backends or not all(
                backend in ("legacy", "cumetal-ir", "native-aot") for backend in backends
            ):
                raise ValueError(f"invalid backends for {project['name']}")
            project["backends"] = list(backends)
        if "timeout" in raw:
            timeout = raw["timeout"]
            if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
                raise ValueError(f"invalid timeout for {project['name']}")
            project["timeout"] = float(timeout)
        if "env" in raw:
            env = raw["env"]
            if not isinstance(env, dict) or not all(
                isinstance(key, str) and key.startswith("CUMETAL_") and isinstance(value, str)
                for key, value in env.items()
            ):
                raise ValueError(f"invalid env for {project['name']}")
            project["env"] = dict(env)
        if project["name"] in names:
            raise ValueError(f"duplicate project name: {project['name']}")
        if project["harness"] not in ("standard", "strict"):
            raise ValueError(f"invalid harness for {project['name']}")
        source = fixtures_root / project["subdir"] / project["source"]
        if not source.is_file():
            raise ValueError(f"missing source for {project['name']}: {source}")
        names.add(project["name"])
        sources.add(source.resolve())
        normalized.append(project)

    discovered = {
        source.resolve()
        for source in fixtures_root.glob("*/*.cu")
        if "build" not in source.parts
    }
    unlisted = sorted(discovered - sources)
    if unlisted:
        relative = ", ".join(str(path.relative_to(fixtures_root)) for path in unlisted)
        raise ValueError(f"unmanifested CUDA fixtures: {relative}")
    return normalized


def run_command(
    command: list[str], cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int, str, bool]:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
        return process.returncode, output, False
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        return 1, output, True


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()
    if args.timeout <= 0:
        print("timeout must be positive", file=sys.stderr)
        return 2
    if args.backend == "native-aot" and (
        args.cumetalc is None or not args.cumetalc.resolve().is_file()
    ):
        print("--cumetalc must name an executable for native-aot", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[2]
    fixtures_root = root / "tests/cuda_projects"
    manifest = args.manifest or fixtures_root / "coverage_manifest.json"
    build_dir = (args.build_dir or root / "build/tests/cuda_projects").resolve()
    output_dir = (args.output_dir or root / "build/cuda-project-sweep").resolve()
    try:
        projects = load_manifest(manifest, fixtures_root)
    except ValueError as exc:
        print(f"manifest error: {exc}", file=sys.stderr)
        return 2
    if args.check_manifest:
        print(f"PASS: {len(projects)} CUDA fixtures enrolled")
        return 0

    selected = set(args.project)
    known = {project["name"] for project in projects}
    unknown = selected - known
    if unknown:
        print(f"unknown projects: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    if selected:
        projects = [project for project in projects if project["name"] in selected]

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(
        tempfile.mkdtemp(prefix="jit-cache-", dir=output_dir)
    ).resolve()
    rows: list[dict[str, Any]] = []
    env = os.environ.copy()
    env.setdefault("CUMETAL_BUILD_DIR", str(root / "build"))
    env["CUMETAL_CUDA_PROJECT_STRICT_CLASSIFICATION"] = "1"
    for project in projects:
        enrolled = project.get("backends")
        if enrolled and args.backend not in enrolled:
            print(
                f"{project['name']}\tnot_enrolled\tbackends={','.join(enrolled)}",
                flush=True,
            )
            continue
        typed_ptx = args.backend == "cumetal-ir"
        native_aot = args.backend == "native-aot"
        if native_aot:
            expected = project.get("expect_pattern", "PASS:")
            if project["name"] == "device_printf_clang":
                expected = "HOST_DONE"
            command = [
                "bash",
                str(root / "tests/functional/run_cumetalc_link_executable.sh"),
                str(args.cumetalc.resolve()),
                str(fixtures_root / project["subdir"] / project["source"]),
                str(output_dir / "native-work" / project["name"]),
                *native_compile_args(project.get("env", {})),
                f"--expect-output={expected}",
            ]
        else:
            harness_name = (
                "run_standalone_cu.sh"
                if typed_ptx or project["harness"] == "standard"
                else "run_strict_standalone_cu.sh"
            )
            command = [
                "bash",
                str(fixtures_root / harness_name),
                str(root),
                str(build_dir),
                project["subdir"],
                project["source"],
                project["binary"],
            ]
            if typed_ptx:
                command.append("cumetal-ir")
            elif project["harness"] == "strict" and project.get("expect_pattern"):
                command.append(project["expect_pattern"])
        # A sweep is a correctness measurement of the compiler under test, not
        # of an arbitrary metallib left by an earlier build. Give each fixture a
        # fresh cache so neither cross-build nor cross-project reuse can conceal
        # a lowering regression.
        project_cache = cache_root / project["name"]
        project_cache.mkdir()
        project_env = env.copy()
        project_env["CUMETAL_CACHE_DIR"] = str(project_cache)
        # A fixture whose contract belongs to one runtime mode (an FP64 mode,
        # for instance) declares it rather than failing under the default.
        project_env.update(project.get("env", {}))
        if project["name"] == "ggml_output_ops" and args.backend == "legacy":
            project_env["CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS"] = "1"
        elif project["name"] == "ggml_output_ops":
            project_env["CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS"] = "0"
        started = time.monotonic()
        # Per-project override for legitimately long runs -- the libdevice
        # probe compiles each of its ~150 kernels through the offline Metal
        # path under the strict harness.
        project_timeout = float(project.get("timeout", args.timeout))
        returncode, output, timed_out = run_command(
            command, root, project_env, project_timeout
        )
        elapsed = time.monotonic() - started
        classification = classify(returncode, output, timed_out)
        log_path = output_dir / f"{project['name']}.log"
        log_path.write_text(output, encoding="utf-8")
        row = {
            **project,
            "backend": args.backend,
            "classification": classification,
            "return_code": "timeout" if timed_out else returncode,
            "elapsed_seconds": round(elapsed, 3),
            "log": str(log_path),
        }
        rows.append(row)
        print(
            f"{project['name']}\t{classification}\trc={row['return_code']}"
            f"\t{elapsed:.2f}s\t{log_path}",
            flush=True,
        )

    summary_path = output_dir / "summary.tsv"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write(
            "project\tsource\tclassification\treturn_code\telapsed_seconds\tlog\n"
        )
        for row in rows:
            summary.write(
                f"{row['name']}\t{row['subdir']}/{row['source']}\t"
                f"{row['classification']}\t{row['return_code']}\t"
                f"{row['elapsed_seconds']:.3f}\t{row['log']}\n"
            )
    counts = Counter(row["classification"] for row in rows)
    json_path = output_dir / "summary.json"
    json_path.write_text(
        json.dumps({"counts": dict(sorted(counts.items())), "projects": rows}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"Summary: {summary_path}")
    print("Classifications: " + ", ".join(f"{key}={counts[key]}" for key in sorted(counts)))
    if args.require_all_pass and counts["pass"] != len(rows):
        return 1
    return 1 if any(counts[status] for status in args.fail_on) else 0


if __name__ == "__main__":
    raise SystemExit(main())
