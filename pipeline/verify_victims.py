import argparse
import json
from pathlib import Path

from config import RESULTS, TABLES


DATASETS = {
    "vit": ("cifar_10", "cifar_100", "food101"),
    "bert": ("mnli", "qqp", "sst2", "qnli"),
    "gpt2": ("mnli", "qqp", "sst2", "qnli"),
    "gpt2_xl": ("sst2",),
}
FOLDERS = {"vit": "ViT", "bert": "bert", "gpt2": "gpt2_base", "gpt2_xl": "gpt2_xl"}


def jobs(pairs=None):
    if pairs:
        selected = []
        for pair in pairs:
            family, separator, dataset = pair.partition(":")
            if not separator or dataset not in DATASETS.get(family, ()):
                raise ValueError(f"Invalid model/dataset pair: {pair}")
            selected.append((family, dataset))
    else:
        selected = [(family, dataset) for family, datasets in DATASETS.items() for dataset in datasets]
    return [(family, dataset, kind) for family, dataset in selected
            for kind in ("train_results", "tsqp_results")]


def check(job, root):
    family, dataset, kind = job
    directory = root / kind / FOLDERS[family] / dataset
    if family == "vit":
        checkpoint = directory / "ckpt.t7"
        files = [checkpoint]
    else:
        checkpoint = directory / "final_checkpoint"
        files = [checkpoint / "config.json"]
        index = checkpoint / "model.safetensors.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards:
                raise ValueError(f"Empty sharded checkpoint index: {index}")
            files.extend(checkpoint / shard for shard in shards)
        elif (checkpoint / "model.safetensors").is_file():
            files.append(checkpoint / "model.safetensors")
        else:
            files.append(checkpoint / "pytorch_model.bin")
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing or empty victim file: {file}")
    if family != "vit":
        config = json.loads(files[0].read_text())
        expected = 3 if dataset == "mnli" else 2
        if config.get("num_labels", expected) != expected:
            raise ValueError(f"Wrong number of labels in {files[0]}")
    return {"model": family, "dataset": dataset, "kind": kind,
            "checkpoint": str(checkpoint), "files": [str(file) for file in files]}


def verify(root, pairs=None):
    root = Path(root).expanduser().resolve()
    records = [check(job, root) for job in jobs(pairs)]
    TABLES.mkdir(parents=True, exist_ok=True)
    target = TABLES / "victim_manifest.json"
    target.write_text(json.dumps({"victim_root": str(root), "checkpoints": records}, indent=2) + "\n")
    print(f"Verified {len(records)} victim checkpoints: {target}", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim-root", type=Path, default=RESULTS)
    parser.add_argument("--pairs", nargs="+", metavar="MODEL:DATASET")
    args = parser.parse_args()
    verify(args.victim_root, args.pairs)
