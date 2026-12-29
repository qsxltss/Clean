import argparse
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TEXT_TASKS = ("mnli", "qqp", "qnli", "sst2")
VIT_TASKS = ("cifar_10", "cifar_100", "food101")
MODELS = ("bert", "gpt2", "gpt2_xl", "vit")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=MODELS)
    selection.add_argument("--pairs", nargs="+", metavar="MODEL:DATASET")
    parser.add_argument("--text-python")
    parser.add_argument("--vit-python")
    parser.add_argument("--hf-cache", type=Path,
                        default=Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser())
    parser.add_argument("--vision-datasets", type=Path,
                        default=ROOT.parents[1] / "GoA-public" / "data" / "datasets")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-recover-data", action="store_true")
    return parser.parse_args()


def gpu_ids(value):
    ids = value.split(",")
    if len(ids) not in (2, 4, 6, 8) or any(not x.isdecimal() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("--gpus requires 2, 4, 6, or 8 distinct, comma-separated GPU IDs")
    return ids


def selected_pairs(args):
    tasks = {"bert": TEXT_TASKS, "gpt2": TEXT_TASKS,
             "gpt2_xl": ("sst2",), "vit": VIT_TASKS}
    if args.pairs:
        pairs = []
        for item in args.pairs:
            family, separator, dataset = item.partition(":")
            if not separator or dataset not in tasks.get(family, ()):
                raise ValueError(f"Invalid --pairs entry: {item}")
            if (family, dataset) not in pairs:
                pairs.append((family, dataset))
        return pairs
    return [(family, dataset) for family in (args.models or MODELS)
            for dataset in tasks[family]]


def resolve_python(explicit, environment):
    if explicit:
        candidate = shutil.which(explicit) if "/" not in explicit else explicit
    else:
        if not shutil.which("conda"):
            raise ValueError(f"Cannot find Conda; pass --{'vit' if environment.endswith('2') else 'text'}-python")
        try:
            base = subprocess.check_output(["conda", "info", "--base"], text=True).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError("Cannot locate Conda base; pass an explicit Python path") from error
        candidate = str(Path(base) / "envs" / environment / "bin" / "python")
    if not candidate or not Path(candidate).is_file() or not os.access(candidate, os.X_OK):
        raise ValueError(f"Python interpreter not found: {candidate or explicit}. "
                         "Use a real environment path, not /path/to/... .")
    return str(Path(candidate).resolve())


def run(command, env, dry_run, expected_output=None):
    print("+", " ".join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if expected_output is not None and (not expected_output.is_file() or not expected_output.stat().st_size):
            raise RuntimeError(f"Command finished without creating a nonempty output: {expected_output}")


def reuse_public_assets(args):
    hf_target = ROOT / "data" / "hf"
    hf_source = args.hf_cache.expanduser().resolve()
    if hf_target.exists():
        print(f"+ reuse {hf_target}", flush=True)
    elif hf_source.is_dir() and hf_source != hf_target.resolve():
        print(f"+ link {hf_target} -> {hf_source}", flush=True)
        if not args.dry_run:
            hf_target.symlink_to(hf_source, target_is_directory=True)
    elif not args.dry_run:
        hf_target.mkdir(parents=True, exist_ok=True)

    source = args.vision_datasets.expanduser().resolve()
    required = {
        "cifar_10": ("cifar-10-batches-py/data_batch_1", "cifar-10-batches-py/test_batch"),
        "cifar_100": ("cifar-100-python/train", "cifar-100-python/test"),
        "food101": ("food-101/meta/train.json", "food-101/images"),
    }
    for name, files in required.items():
        dataset_source = source / name
        if all((dataset_source / part).exists() for part in files):
            target = ROOT / "data" / "datasets" / name
            print(f"+ {'reuse' if target.exists() else 'link'} {target} -> {dataset_source}", flush=True)
            if not args.dry_run and not target.exists():
                target.symlink_to(dataset_source, target_is_directory=True)
        else:
            print(f"+ {name}: no complete local copy; torchvision will download it", flush=True)


def main():
    args = parse_args()
    try:
        ids = gpu_ids(args.gpus)
        pairs = selected_pairs(args)
        text_python = resolve_python(args.text_python, "game-of-arrows1") if any(
            family != "vit" for family, _ in pairs) else None
        vit_python = resolve_python(args.vit_python, "game-of-arrows2") if any(
            family == "vit" for family, _ in pairs) else None
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not args.dry_run:
        try:
            available = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
            ).splitlines()
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"Cannot inspect NVIDIA GPUs: {error}") from error
        missing = sorted(set(ids) - set(available))
        if missing:
            raise SystemExit(f"GPU IDs not available: {', '.join(missing)}")

    targets = [ROOT / "data", ROOT / "results" / "train_results", ROOT / "results" / "tsqp_results"]
    names = {"bert": "bert", "gpt2": "gpt2_base", "gpt2_xl": "gpt2_xl", "vit": "ViT"}
    outputs = [ROOT / "results" / kind / names[family] / dataset
               for family, dataset in pairs for kind in ("train_results", "tsqp_results")]
    if not args.skip_recover_data:
        outputs += [ROOT / "data" / "recover_data" / names[family] / dataset
                    for family, dataset in pairs]
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.dry_run:
        raise SystemExit("Selected pair already has output; refusing to overwrite: " + ", ".join(existing))

    env = os.environ.copy()
    env.update({
        "HF_HOME": str(ROOT / "data" / "hf"),
        "HF_DATASETS_CACHE": str(ROOT / "data" / "hf" / "datasets"),
        "TORCH_HOME": str(ROOT / "data" / "torch"),
        "XDG_CACHE_HOME": str(ROOT / "data" / "cache"),
        "GOA_LOCAL_METRICS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_DISABLED": "true",
    })
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if not args.dry_run:
        for path in targets:
            path.mkdir(parents=True, exist_ok=True)
        (ROOT / "data" / "datasets").mkdir(parents=True, exist_ok=True)
        if not args.skip_recover_data:
            (ROOT / "data" / "recover_data").mkdir(parents=True, exist_ok=True)
    reuse_public_assets(args)

    for family, dataset in pairs:
        python = vit_python if family == "vit" else text_python
        visible = ids[0] if family == "vit" else ",".join(ids)
        job_env = dict(env, CUDA_VISIBLE_DEVICES=visible)
        for tsqp in (False, True):
            output = ROOT / "results" / ("tsqp_results" if tsqp else "train_results")
            if family == "vit":
                cmd = [python, "train/train_vit.py", "--dataset", dataset,
                       "--output_dir", str(output / "ViT"), "--tsqp", str(tsqp).lower()]
            elif family == "gpt2_xl":
                cmd = [python, "train/train_gpt2_xl.py", "--dataset", dataset,
                       "--output_dir", str(output), "--gpus", visible, "--tsqp", str(tsqp).lower()]
            else:
                model = "bert-base-cased" if family == "bert" else "gpt2"
                cmd = [python, "train/train.py", "--dataset", dataset, "--model", model,
                       "--output_dir", str(output), "--gpus", visible, "--tsqp", str(tsqp).lower()]
            print(f"[{family}/{dataset}/{'tsqp' if tsqp else 'train'}] GPUs={visible}", flush=True)
            pair_dir = output / names[family] / dataset
            expected = pair_dir / ("ckpt.t7" if family == "vit" else "final_checkpoint/config.json")
            run(cmd, job_env, args.dry_run, expected)
        if not args.skip_recover_data:
            recovery_dir = ROOT / "data" / "recover_data" / names[family] / dataset
            expected = recovery_dir / ("recover_dataset.pth" if family == "vit" else "recover_data.json")
            run([python, "scripts/prepare_recover_data.py", "--family", family,
                 "--dataset", dataset], job_env, args.dry_run, expected)

    print("Finished preparing fresh GoA data and checkpoints.", flush=True)


if __name__ == "__main__":
    main()
