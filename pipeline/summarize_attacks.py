import ast
import csv
import re
from pathlib import Path

from config import ROOT, RUN, EVALUATE_ATTACKS as EVALUATIONS


MODEL_DIRS = {"vit": "ViT", "bert": "bert", "gpt2": "gpt2_base", "gpt2xl": "gpt2_xl"}
DATASETS = {
    "vit": ("cifar_10", "cifar_100", "food101"),
    "bert": ("mnli", "qqp", "qnli", "sst2"),
    "gpt2": ("mnli", "qqp", "qnli", "sst2"),
    "gpt2xl": ("sst2",),
}
METHODS = ("soter", "tsqp", "translinkguard", "tempo", "shadownet", "arrowcloak")
PATTERN = re.compile(r"of ([\w]+)-([\w]+) on ([\w]+):\s*(.*)")


def read_metrics(path):
    result = {}
    for line in path.read_text().splitlines():
        match = PATTERN.search(line)
        if not match:
            continue
        model, method, dataset, payload = match.groups()
        if payload.startswith("{"):
            metrics = ast.literal_eval(payload)
            accuracy = 100 * metrics["eval_accuracy"]
            f1 = 100 * metrics["eval_f1"] if "eval_f1" in metrics else None
            loss = metrics["eval_loss"]
        else:
            values = re.fullmatch(r"([\d.]+)%,\s*([\d.]+)", payload)
            if values is None:
                raise ValueError(f"Unexpected metrics in {path}: {payload}")
            accuracy, loss = map(float, values.groups())
            f1 = None
        result[(model, dataset, method)] = {
            "model": model,
            "dataset": dataset,
            "method": method,
            "accuracy_percent": round(accuracy, 4),
            "f1_percent": round(f1, 4) if f1 is not None else "",
            "loss": round(loss, 6),
            "source": str(path.relative_to(ROOT)),
        }
    return result


def main():
    rows = []
    for model, datasets in DATASETS.items():
        model_dir = MODEL_DIRS[model]
        for dataset in datasets:
            folder = EVALUATIONS / model_dir / dataset
            found = {}
            for name in ("recover_results.txt", "arrowcloak_results.txt"):
                found.update(read_metrics(folder / name))
            for method in METHODS:
                key = (model_dir, dataset, method)
                if key not in found:
                    raise RuntimeError(f"Missing evaluation: {key}")
                rows.append(found[key])
    if len(rows) != 72:
        raise RuntimeError(f"Expected 72 recovery metrics, got {len(rows)}")
    csv_path = RUN / "recovery_metrics.csv"
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "| 模型 | 数据集 | SOTER | TSQP | TransLinkGuard | Tempo | ShadowNet | ArrowCloak |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lookup = {(row["model"], row["dataset"], row["method"]): row for row in rows}
    for model, datasets in DATASETS.items():
        for dataset in datasets:
            model_dir = MODEL_DIRS[model]
            scores = [f"{lookup[(model_dir, dataset, method)]['accuracy_percent']:.2f}" for method in METHODS]
            markdown.append("| " + " | ".join((model_dir, dataset, *scores)) + " |")
    markdown.append("")
    (RUN / "recovery_report.md").write_text("\n".join(markdown))
    print(f"Wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
