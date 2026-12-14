"""Package the local ReSel codebase into a self-contained Kaggle GPU Kernel.

No GitHub push required: packs `pyproject.toml`, `src/`, `experiments/`, and `tests/`
(~15 KB compressed) into `kaggle_kernel/resel_kaggle_runner.py` + `kernel-metadata.json`,
ready to run on Kaggle Free-Tier GPU via:

    .venv/bin/kaggle kernels push -p kaggle_kernel
    .venv/bin/kaggle kernels status <username>/<slug>
    .venv/bin/kaggle kernels output <username>/<slug> -p runs/kaggle_t4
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
]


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
            arcname = str(fpath.relative_to(root))
            tar.add(fpath, arcname=arcname)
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
    return "<YOUR_KAGGLE_USERNAME>"


RUNNER_TEMPLATE = '''"""Auto-generated self-contained Kaggle GPU runner for ReSel benchmarks."""

import base64
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = Path("/tmp/resel_repo")
OUT = Path("/tmp/resel_outputs")
OUT.mkdir(parents=True, exist_ok=True)

ARCHIVE_B64 = """__ARCHIVE_B64__"""


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> None:
    print(f"\\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def main() -> None:
    print("=== Extracting embedded ReSel codebase ===", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    REPO.mkdir(parents=True, exist_ok=True)

    raw = base64.b64decode(ARCHIVE_B64)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        tar.extractall(path=REPO)

    # Preserve Kaggle's pre-installed CUDA PyTorch; install adaptive-selector cleanly in <1s
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", "."], cwd=REPO)

    # Ensure optional LLM SFT libraries are present (native PyTorch LoRA needs no peft/torchao!)
    if not __SKIP_LLM__:
        missing = []
        for pkg in ("datasets", "transformers"):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if missing:
            run([sys.executable, "-m", "pip", "install", "-q", *missing], cwd=REPO)

    # Verify GPU + unit tests first
    run([sys.executable, "-c", "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"])
    run([sys.executable, "-m", "pytest", "-q"], cwd=REPO)

    # Store dataset tarballs in /tmp so Kaggle outputs stay <300 KB
    cmd = [
        sys.executable,
        "experiments/kaggle_all_in_one.py",
        "--budget-sec", "__BUDGET_SEC__",
        "--vfm-budget-sec", "__VFM_BUDGET_SEC__",
        "--data-root", "/tmp/resel_data",
        "--device", "cuda",
        "--amp",
        "--out-dir", str(OUT),
    ]
    if __SKIP_VFM__:
        cmd.append("--skip-vfm")
    if __SKIP_LLM__:
        cmd.append("--skip-llm")
    run(cmd, cwd=REPO)

    # Generate publication-grade wall-clock Pareto charts
    if (OUT / "cifar100_stress.json").exists():
        run([
            sys.executable,
            "experiments/plot_pareto.py",
            "--glob", str(OUT / "cifar100_stress.json"),
            "--out", str(OUT / "cifar100_stress_pareto.png"),
            "--title", "Real CIFAR-100 Stress (Noise + Dups + Long-Tail): Accuracy vs. Wall-Clock GPU Sec",
        ], cwd=REPO)

    vfm_logs = list(OUT.glob("vfm_*.json"))
    if vfm_logs:
        run([
            sys.executable,
            "experiments/plot_pareto.py",
            "--glob", str(OUT / "vfm_*.json"),
            "--out", str(OUT / "vfm_pareto.png"),
            "--title", "Pretrained 224x224 ViT-B/16 (86M, 196 Tokens): Accuracy vs. Wall-Clock GPU Sec",
        ], cwd=REPO)

    # Copy key deliverables straight to /kaggle/working for easy `kaggle kernels output` download
    dash = REPO / "demo" / "resel_dashboard.html"
    if dash.exists():
        shutil.copy2(dash, OUT / "resel_dashboard.html")
        shutil.copy2(dash, WORK / "resel_dashboard.html")

    for artifact in sorted(OUT.glob("*")):
        if artifact.is_file():
            shutil.copy2(artifact, WORK / artifact.name)
            print(f"Saved output artifact: {artifact.name} ({artifact.stat().st_size} bytes)", flush=True)

    print("\\n=== ReSel Kaggle GPU Suite Complete ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    p = argparse.ArgumentParser(description="Build self-contained Kaggle GPU kernel package.")
    p.add_argument("--username", type=str, default=None, help="Kaggle username (auto-detected from ~/.kaggle/kaggle.json if present)")
    p.add_argument("--slug", type=str, default="resel-adaptive-selector-benchmarks", help="Kaggle kernel slug")
    p.add_argument("--title", type=str, default="ReSel Adaptive Selector Benchmarks", help="Kaggle kernel title")
    p.add_argument("--budget-sec", type=float, default=90.0, help="Wall-clock seconds per method for CIFAR-100 suites")
    p.add_argument("--vfm-budget-sec", type=float, default=120.0, help="Wall-clock seconds per method for 224x224 ViT-B/16 VFM")
    p.add_argument("--skip-vfm", action="store_true")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--public", action="store_true", help="Make kernel public (default: private)")
    p.add_argument("--out-dir", type=str, default="kaggle_kernel")
    args = p.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    username = detect_kaggle_username(args.username)
    b64_payload = build_tar_b64(ROOT)

    script_text = (
        RUNNER_TEMPLATE
        .replace("__ARCHIVE_B64__", b64_payload)
        .replace("__BUDGET_SEC__", str(args.budget_sec))
        .replace("__VFM_BUDGET_SEC__", str(args.vfm_budget_sec))
        .replace("__SKIP_VFM__", "True" if args.skip_vfm else "False")
        .replace("__SKIP_LLM__", "True" if args.skip_llm else "False")
    )
    code_path = out_dir / "resel_kaggle_runner.py"
    code_path.write_text(script_text)

    metadata = {
        "id": f"{username}/{args.slug}",
        "title": args.title,
        "code_file": "resel_kaggle_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "false" if args.public else "true",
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

    print(f"Built self-contained Kaggle kernel in: {out_dir}")
    print(f"  - Script:   {code_path.name} ({code_path.stat().st_size / 1024:.1f} KB)")
    print(f"  - Metadata: {meta_path.name} (id={metadata['id']}, gpu=true, internet=true)")
    if username.startswith("<"):
        print("\nNOTE: Kaggle username not detected yet. Pass --username <your_kaggle_username> or configure ~/.kaggle/kaggle.json.")


if __name__ == "__main__":
    main()
