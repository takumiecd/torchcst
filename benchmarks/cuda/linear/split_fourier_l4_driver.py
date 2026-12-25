"""Standalone Colab L4 Pool verification & benchmark driver for Split Fourier CUDA.

Follows tools/colab-l4-pool/SKILL.md:
- Verifies actual CUDA device identity, capability, VRAM, PyTorch, CUDA, Triton, and nvcc.
- Ensures `ninja` (and `pytest`) are available without mutating system packages
  (installs into a temporary job-local directory only if missing from PATH / environment).
- Runs pytest on tests/test_split_fourier.py and tests/test_split_fourier_cuda.py and
  records exact pass/fail/skip counts to pytest_summary.json. Exits nonzero if pytest fails.
- Runs Suite 1 (qk), Suite 2 (scaling), Suite 3 (moment_opt, including rectangular
  MLP & wide W=8/W=4 NUFFT arms), and Suite 4 (multilayer 24 & 48 tables) in clean
  subprocesses and writes env.json, pytest_summary.json, bench_qk_l4.json,
  bench_scaling_l4.json, bench_moment_opt_l4.json, and bench_multilayer_l4.json
  under os.environ["CST_JOB_OUTPUT"] (default: ./output/l4_driver).
- Never detaches background processes or modifies system packages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch


def _detect_nvcc_version() -> str | None:
    candidates = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(str(Path(root) / "bin" / "nvcc"))
    found = shutil.which("nvcc")
    if found:
        candidates.append(found)
    for nvcc in candidates:
        if not nvcc or not Path(nvcc).exists():
            continue
        try:
            proc = subprocess.run(
                [nvcc, "--version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                return lines[-1] if lines else proc.stdout.strip()
        except Exception:
            continue
    return None


def _detect_triton_version() -> str | None:
    try:
        import triton

        return getattr(triton, "__version__", "installed")
    except Exception:
        return None


def _detect_git_commit(repo_root: Path) -> str | None:
    if not (repo_root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def _collect_env(repo_root: Path, *, require_l4: bool) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for split_fourier_l4_driver.py")
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    device_name = torch.cuda.get_device_name(0)
    is_l4 = "L4" in device_name
    env = {
        "device_name": device_name,
        "is_nvidia_l4": is_l4,
        "compute_capability": list(cc),
        "sm_arch": f"sm_{cc[0]}{cc[1]}",
        "total_memory_bytes": int(props.total_memory),
        "total_memory_gib": round(props.total_memory / (1024.0**3), 3),
        "multi_processor_count": int(props.multi_processor_count),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "triton_version": _detect_triton_version(),
        "nvcc_version": _detect_nvcc_version(),
        "python_version": sys.version,
        "git_commit": _detect_git_commit(repo_root),
        "repo_root": str(repo_root),
    }
    if cc < (8, 0):
        raise RuntimeError(
            f"Split Fourier CUDA requires compute capability >= 8.0, got {cc} ({device_name})"
        )
    if require_l4 and not is_l4:
        raise RuntimeError(
            f"Expected NVIDIA L4 accelerator (--require-l4), got {device_name!r}"
        )
    return env


def _ensure_job_local_tools(env_map: dict[str, str]) -> tuple[Path | None, dict[str, str]]:
    """Install ninja/pytest into a temporary job-local target dir ONLY if missing."""
    missing = []
    if shutil.which("ninja", path=env_map.get("PATH")) is None:
        missing.append("ninja")
    try:
        import pytest as _pytest  # noqa: F401
    except ImportError:
        missing.append("pytest")

    if not missing:
        return None, env_map

    tools_dir = Path(tempfile.mkdtemp(prefix="cst_l4_tools_"))
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-input",
        "--disable-pip-version-check",
        "--target",
        str(tools_dir),
        *missing,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        shutil.rmtree(tools_dir, ignore_errors=True)
        raise RuntimeError(
            f"Failed to install job-local tools {missing}: {proc.stderr or proc.stdout}"
        )

    updated = dict(env_map)
    bin_dir = str(tools_dir / "bin")
    updated["PATH"] = f"{bin_dir}{os.pathsep}{updated.get('PATH', '')}"
    py_path = updated.get("PYTHONPATH", "")
    updated["PYTHONPATH"] = (
        f"{tools_dir}{os.pathsep}{py_path}" if py_path else str(tools_dir)
    )
    return tools_dir, updated


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "errors": 0,
        "xfailed": 0,
        "xpassed": 0,
    }
    # Match pytest's final summary line, e.g. "215 passed, 2 skipped in 14.32s"
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    summary_line = ""
    for ln in reversed(lines):
        if re.search(r"\b(passed|failed|error|errors|skipped)\b", ln):
            summary_line = ln
            break
    patterns = (
        ("passed", r"(\d+)\s+passed"),
        ("failed", r"(\d+)\s+failed"),
        ("skipped", r"(\d+)\s+skipped"),
        ("errors", r"(\d+)\s+errors?"),
        ("xfailed", r"(\d+)\s+xfailed"),
        ("xpassed", r"(\d+)\s+xpassed"),
    )
    for key, pat in patterns:
        match = re.search(pat, summary_line)
        if match:
            counts[key] = int(match.group(1))
    return counts


def _run_pytest(
    repo_root: Path, out_dir: Path, sub_env: dict[str, str]
) -> tuple[int, dict]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_split_fourier.py",
        "tests/test_split_fourier_cuda.py",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    (out_dir / "pytest_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (out_dir / "pytest_stderr.log").write_text(proc.stderr, encoding="utf-8")
    counts = _parse_pytest_counts(proc.stdout + "\n" + proc.stderr)
    summary = {
        "command": cmd,
        "returncode": int(proc.returncode),
        "duration_seconds": round(elapsed, 3),
        "counts": counts,
        "stdout_tail": proc.stdout.splitlines()[-40:],
        "stderr_tail": proc.stderr.splitlines()[-40:],
    }
    (out_dir / "pytest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return proc.returncode, summary


def _run_bench_suite(
    repo_root: Path,
    out_dir: Path,
    sub_env: dict[str, str],
    *,
    suite: str,
    json_name: str,
    extra_args: list[str],
) -> int:
    json_path = out_dir / json_name
    md_path = out_dir / json_name.replace(".json", ".md")
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.cuda.linear.split_fourier_bench",
        "--suite",
        suite,
        "--output-json",
        str(json_path),
        "--output-md",
        str(md_path),
        *extra_args,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    stem = json_name.removesuffix(".json")
    (out_dir / f"{stem}_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (out_dir / f"{stem}_stderr.log").write_text(proc.stderr, encoding="utf-8")
    print(
        json.dumps(
            {
                "suite": suite,
                "returncode": proc.returncode,
                "duration_seconds": round(elapsed, 3),
                "output_json": str(json_path),
            }
        ),
        flush=True,
    )
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone Colab L4 Pool driver for Split Fourier CUDA tests and benchmarks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to $CST_JOB_OUTPUT or ./output/l4_driver).",
    )
    parser.add_argument(
        "--require-l4",
        action="store_true",
        help="Fail fast if the detected CUDA device is not an NVIDIA L4.",
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Run only environment capture and pytest.",
    )
    parser.add_argument(
        "--qk-steps", type=int, default=100, help="Timed steps for Suite 1 (qk)."
    )
    parser.add_argument(
        "--scaling-steps", type=int, default=50, help="Timed steps for Suite 2 (scaling)."
    )
    parser.add_argument(
        "--moment-steps", type=int, default=100, help="Timed steps for Suite 3 (moment_opt)."
    )
    parser.add_argument(
        "--multilayer-steps",
        type=int,
        default=100,
        help="Timed steps for Suite 4 (multilayer 24 & 48 tables).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(os.environ.get("CST_JOB_OUTPUT", "./output/l4_driver"))
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env_info = _collect_env(repo_root, require_l4=args.require_l4)

    sub_env = dict(os.environ)
    python_paths = [str(repo_root / "src"), str(repo_root)]
    if sub_env.get("PYTHONPATH"):
        python_paths.append(sub_env["PYTHONPATH"])
    sub_env["PYTHONPATH"] = os.pathsep.join(python_paths)

    tools_dir = None
    try:
        tools_dir, sub_env = _ensure_job_local_tools(sub_env)
        env_info["ninja_path"] = shutil.which("ninja", path=sub_env.get("PATH"))
        env_info["job_local_tools_used"] = tools_dir is not None
        (out_dir / "env.json").write_text(
            json.dumps(env_info, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"stage": "env", **env_info}), flush=True)

        pytest_rc, pytest_summary = _run_pytest(repo_root, out_dir, sub_env)
        print(
            json.dumps(
                {
                    "stage": "pytest",
                    "returncode": pytest_rc,
                    "counts": pytest_summary["counts"],
                    "duration_seconds": pytest_summary["duration_seconds"],
                }
            ),
            flush=True,
        )
        if pytest_rc != 0:
            return pytest_rc

        if args.skip_benchmarks:
            return 0

        bench_specs = [
            (
                "qk",
                "bench_qk_l4.json",
                [
                    "--widths",
                    "64,128,256,512",
                    "--steps",
                    str(args.qk_steps),
                    "--warmup",
                    "12",
                ],
            ),
            (
                "scaling",
                "bench_scaling_l4.json",
                [
                    "--scaling-widths",
                    "512,1024,2048,4096,8192",
                    "--scaling-batches",
                    "64,128",
                    "--steps",
                    str(args.scaling_steps),
                    "--warmup",
                    "8",
                ],
            ),
            (
                "moment_opt",
                "bench_moment_opt_l4.json",
                [
                    "--steps",
                    str(args.moment_steps),
                    "--warmup",
                    "12",
                ],
            ),
            (
                "multilayer",
                "bench_multilayer_l4.json",
                [
                    "--steps",
                    str(args.multilayer_steps),
                    "--warmup",
                    "12",
                ],
            ),
        ]
        exit_code = 0
        for suite, json_name, extra in bench_specs:
            rc = _run_bench_suite(
                repo_root,
                out_dir,
                sub_env,
                suite=suite,
                json_name=json_name,
                extra_args=extra,
            )
            if rc != 0:
                exit_code = rc
        return exit_code
    finally:
        if tools_dir is not None:
            shutil.rmtree(tools_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
