import argparse
import os
from pathlib import Path
import subprocess

from config import RECOVER, ROOT, WEIGHTS, python_executable, gpu_ids
from verify_victims import FOLDERS, check, jobs


def output_file(root, family, dataset):
    name = "recover_dataset.pth" if family == "vit" else "recover_data.json"
    return root / FOLDERS[family] / dataset / name


def require_recovery_files(target):
    """Check only that downstream jobs have the query files they need."""
    for family, dataset, kind in jobs():
        if kind != "train_results":
            continue
        key = f"{family}:{dataset}"
        output = output_file(target, family, dataset)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"Missing recovery data for {key}: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim-root", type=Path, default=WEIGHTS)
    parser.add_argument("--recover-root", type=Path, default=RECOVER)
    parser.add_argument("--pairs", nargs="+", metavar="MODEL:DATASET")
    args = parser.parse_args()
    source = args.victim_root.expanduser().resolve()
    target = args.recover_root.expanduser().resolve()
    selected = [(family, dataset) for family, dataset, kind in jobs(args.pairs)
                if kind == "train_results"]

    for family, dataset in selected:
        output = output_file(target, family, dataset)
        if output.is_file() and output.stat().st_size:
            print(f"[recover-data] skip existing: {output}", flush=True)
            continue
        if output.exists():
            raise RuntimeError(f"Recovery output is not a nonempty file: {output}")

        record = check((family, dataset, "train_results"), source)
        interpreter = python_executable(family == "vit")
        checkpoint_dir = (str(Path(record["checkpoint"]).parent) if family == "vit"
                          else record["checkpoint"])
        command = [interpreter, str(ROOT / "scripts" / "prepare_recover_data.py"),
                   "--family", family, "--dataset", dataset,
                   "--checkpoint-dir", checkpoint_dir,
                   "--output-dir", str(output.parent)]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu_ids()[0]),
                   HF_HOME=str(ROOT / "data" / "hf"),
                   HF_DATASETS_CACHE=str(ROOT / "data" / "hf" / "datasets"),
                   TORCH_HOME=str(ROOT / "data" / "torch"),
                   TOKENIZERS_PARALLELISM="false")
        print(f"[recover-data] {family}:{dataset} -> {output}", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"Recovery data was not generated: {output}")


if __name__ == "__main__":
    main()
