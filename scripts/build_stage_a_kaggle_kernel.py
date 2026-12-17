"""Build a self-contained Kaggle T4 GPU kernel for Stage A / Gate A pilots.

Packages `pyproject.toml`, `src/`, `experiments/`, `tests/`, `research/manifests/`,
and `research/configs/` into `kaggle_kernel_stage_a/` so Nikhil can push & fetch via:

    .venv/bin/python scripts/build_stage_a_kaggle_kernel.py --pilot pilot1 --username nikhilfrancisgiji
    .venv/bin/kaggle kernels push -p kaggle_kernel_stage_a
    .venv/bin/kaggle kernels output nikhilfrancisgiji/twinsieve-stage-a-pilot -p research/results/kaggle_pilot1
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_PATHS = [
    "pyproject.toml",
    "src",
    "experiments",
    "tests",
    "research/manifests",
    "research/configs",
]

PILOT_COMMANDS: dict[str, list[list[str]]] = {
    # Pilot 1 (~25 min / ~0.4 GPU hr): single-seed calibration + immediate A5/A6/A7/A7b signal check
    "pilot1": [
        [
            "experiments/stage_a_benchmark.py",
            "--dataset", "cifar100",
            "--regime", "stress",
            "--backbone", "compact_vit_32",
            "--methods",
            "a0_uniform_full",
            "a1_macro_full",
            "a5_macro_random_patch",
            "a6_macro_static_sobel",
            "a7_macro_learned_micro",
            "a7b_macro_learned_no_aux",
            "b2_faithful_semdedup",
            "--seeds", "42",
            "--scaffold-mode", "2d_grid",
            "--keep-ratio", "0.72",
            "--budget-sec", "90.0",
            "--eval-every-sec", "20.0",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_pilot1",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
        [
            "experiments/stage_a_benchmark.py",
            "--dataset", "cifar100_224",
            "--regime", "stress",
            "--backbone", "vit_b_16",
            "--methods",
            "a0_uniform_full",
            "a5_macro_random_patch",
            "a6_macro_static_sobel",
            "a7_macro_learned_micro",
            "a7b_macro_learned_no_aux",
            "b2_faithful_semdedup",
            "--seeds", "42",
            "--scaffold-mode", "2d_grid",
            "--keep-ratio", "0.55",
            "--batch-size", "64",
            "--lr", "0.0003",
            "--weight-decay", "0.02",
            "--clusters", "32",
            "--budget-sec", "150.0",
            "--eval-every-sec", "25.0",
            "--amp",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_pilot1",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
    ],
    # Focused Gate A Part 1 (~1.9 GPU hr): 3-seed 120s CIFAR-100 Stress & Clean (9 methods)
    "gate_a_focused_cifar100": [
        [
            "experiments/stage_a_benchmark.py",
            "--config", "research/configs/stage_a_focused_cifar100.json",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_gate_a_focused_cifar100",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
    ],
    # Focused Gate A Part 2 (~2.2 GPU hr): 3-seed 270s (~1.8-epoch) 224x224 ViT-B/16 Stress (9 methods)
    "gate_a_focused_vitb16": [
        [
            "experiments/stage_a_benchmark.py",
            "--config", "research/configs/stage_a_focused_vitb16.json",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_gate_a_focused_vitb16",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
    ],
    # Pilot 2A (~3.8 GPU hr): Full 3-seed CIFAR-100 Stress & Clean Gate A factorial
    "gate_a_cifar100": [
        [
            "experiments/stage_a_benchmark.py",
            "--config", "research/configs/stage_a_pilot_cifar100.json",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_gate_a_cifar100",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
    ],
    # Pilot 2B (~3.0 GPU hr): Full 3-seed 5-min (~2-3 epoch) 224x224 ViT-B/16 Gate A factorial
    "gate_a_vitb16": [
        [
            "experiments/stage_a_benchmark.py",
            "--config", "research/configs/stage_a_pilot_vitb16.json",
            "--device", "cuda",
            "--data-root", "/tmp/twinsieve_data",
            "--results-dir", "/kaggle/working/results_gate_a_vitb16",
            "--registry-csv", "/kaggle/working/stage_a_registry.csv",
            "--resume",
        ],
    ],
}


def _iter_repo_files(root: Path, rel_paths: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for rel in rel_paths:
        p = root / rel
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts and not child.name.endswith(".pyc"):
                    files.append(child)
    return files


def build_tar_b64(root: Path) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for fpath in _iter_repo_files(root, INCLUDE_PATHS):
            tar.add(fpath, arcname=str(fpath.relative_to(root)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def detect_kaggle_username(explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    cfg_path = Path.home() / ".kaggle" / "kaggle.json"
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text())
            if data.get("username"):
                return str(data["username"]).strip()
        except Exception:
            pass
    return "nikhilfrancisgiji"


RUNNER_TEMPLATE = '''"""Auto-generated self-contained Kaggle T4 runner for TwinSieve Stage A (__PILOT_NAME__)."""

import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = Path("/tmp/twinsieve_stage_a_repo")
ARCHIVE_B64 = """__ARCHIVE_B64__"""
COMMANDS = json.loads("""__COMMANDS_JSON__""")


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    print("=== Extracting TwinSieve Stage A codebase (__PILOT_NAME__) ===", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    REPO.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARCHIVE_B64)), mode="r:gz") as tar:
        tar.extractall(path=REPO)

    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", "."], cwd=REPO)
    run([sys.executable, "-c", "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"])
    run([sys.executable, "-m", "pytest", "-q", "tests/test_core.py", "tests/test_stage_a_controls.py"], cwd=REPO)

    for cmd_args in COMMANDS:
        run([sys.executable, *cmd_args], cwd=REPO)

    # Zip JSON results cleanly for fast `kaggle kernels output` download alongside stage_a_registry.csv
    res_dirs = [p for p in WORK.glob("results_*") if p.is_dir()]
    if res_dirs:
        archive_path = WORK / "stage_a___PILOT_NAME___results.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for d in res_dirs:
                tar.add(d, arcname=d.name)
        print(f"Packed results archive: {archive_path} ({archive_path.stat().st_size} bytes)", flush=True)

    print("\\n=== TwinSieve Stage A (__PILOT_NAME__) Complete ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    p = argparse.ArgumentParser(description="Package TwinSieve Stage A pilot for Kaggle T4.")
    p.add_argument("--pilot", choices=sorted(PILOT_COMMANDS.keys()), default="pilot1")
    p.add_argument("--username", type=str, default=None)
    p.add_argument("--slug", type=str, default="")
    p.add_argument("--out-dir", type=str, default="kaggle_kernel_stage_a")
    args = p.parse_args()

    username = detect_kaggle_username(args.username)
    slug = args.slug or f"twinsieve-stage-a-{args.pilot.replace('_', '-')}"
    title = f"TwinSieve Stage A {args.pilot.replace('_', ' ').title()}"
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    b64_payload = build_tar_b64(ROOT)
    cmds_json = json.dumps(PILOT_COMMANDS[args.pilot]).replace("\\", "\\\\").replace('"', '\\"')
    script_text = (
        RUNNER_TEMPLATE
        .replace("__PILOT_NAME__", args.pilot)
        .replace("__ARCHIVE_B64__", b64_payload)
        .replace("__COMMANDS_JSON__", cmds_json)
    )
    code_path = out_dir / "twinsieve_stage_a_runner.py"
    code_path.write_text(script_text)

    metadata = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": "twinsieve_stage_a_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Built Stage A Kaggle kernel ({args.pilot}) in: {out_dir}")
    print(f"  - Script:   {code_path.name} ({code_path.stat().st_size / 1024:.1f} KB)")
    print(f"  - Metadata: {meta_path.name} (id={metadata['id']})")
    print(f"\nPush command:\n  .venv/bin/kaggle kernels push -p {args.out_dir}")
    print(f"Download outputs:\n  .venv/bin/kaggle kernels output {metadata['id']} -p research/results/{args.pilot}")


if __name__ == "__main__":
    main()
