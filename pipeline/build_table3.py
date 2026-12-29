import csv
import html
import json
import re
from pathlib import Path
from statistics import mean

from config import ROOT, TABLES as HERE, MOBF, RUN, EVALUATE_TABLES as BASELINES
RECOVERY = RUN / "recovery_metrics.csv"

MODELS = (
    ("vit", "ViT-Base", "ViT", (("cifar_10", "C10"), ("cifar_100", "C100"), ("food101", "F101"))),
    ("bert", "BERT-Base", "bert", (("mnli", "MNLI"), ("qqp", "QQP"), ("sst2", "SST-2"), ("qnli", "QNLI"))),
    ("gpt2", "GPT2-Base", "gpt2_base", (("mnli", "MNLI"), ("qqp", "QQP"), ("sst2", "SST-2"), ("qnli", "QNLI"))),
    ("gpt2xl", "GPT2-XL", "gpt2_xl", (("sst2", "SST-2"),)),
)
METHODS = (("soter", "SOTER"), ("tsqp", "TSQP"),
           ("translinkguard", "TransLinkGuard"), ("tempo", "Tempo"),
           ("shadownet", "ShadowNet"))


def baseline_accuracy(path):
    if not path.exists():
        return None
    data = path.read_text(errors="replace")
    match = re.search(r"['\"]eval_accuracy['\"]:\s*([0-9.]+)", data)
    if match:
        return 100 * float(match.group(1))
    match = re.search(r":\s*([0-9.]+)%", data)
    return float(match.group(1)) if match else None


def arrowmatch_lookup():
    with RECOVERY.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(row["model"], row["dataset"], row["method"]): row for row in rows}


def cell(value):
    return f"{value:.2f}%" if value is not None else "—"


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    recovered = arrowmatch_lookup()
    rows = []
    sources = []
    for arch, label, folder, datasets in MODELS:
        for dataset, display_dataset in datasets:
            base_dir = BASELINES / folder / dataset
            white_path = base_dir / "whitebox_results.txt"
            black_path = base_dir / "blackbox_results.txt"
            row = {"model": label, "dataset": display_dataset,
                   "whitebox": baseline_accuracy(white_path),
                   "blackbox": baseline_accuracy(black_path)}
            for kind, path in (("whitebox", white_path), ("blackbox", black_path)):
                sources.append({"model": label, "dataset": display_dataset,
                                "method": kind, "accuracy_percent": row[kind],
                                "source": str(path.relative_to(ROOT)) if path.exists() else ""})
            for method, _ in METHODS:
                mobf_path = MOBF / f"{arch}_{dataset}_{method}" / "metrics.json"
                if mobf_path.exists():
                    metrics = json.loads(mobf_path.read_text())
                    mobf_value = metrics["accuracy_percent"]
                    if metrics["method"] != method or metrics["dataset"] != dataset:
                        raise ValueError(f"M_obf metadata mismatch: {mobf_path}")
                else:
                    mobf_value = None
                row[f"{method}_mobf"] = mobf_value
                sources.append({"model": label, "dataset": display_dataset,
                                "method": f"{method}_mobf", "accuracy_percent": mobf_value,
                                "source": str(mobf_path.relative_to(ROOT)) if mobf_path.exists() else ""})
                record = recovered.get((folder, dataset, method))
                value = float(record["accuracy_percent"]) if record else None
                row[f"{method}_arrowmatch"] = value
                sources.append({"model": label, "dataset": display_dataset,
                                "method": f"{method}_arrowmatch", "accuracy_percent": value,
                                "source": record["source"] if record else ""})
            rows.append(row)
    if len(rows) != 12 or len(sources) != 144:
        raise ValueError(f"Expected 12 data rows and 144 scores, got {len(rows)}, {len(sources)}")

    headers = ["model", "dataset"] + [f"{m}_{kind}" for m, _ in METHODS
                                      for kind in ("mobf", "arrowmatch")] + ["whitebox", "blackbox"]
    with (HERE / "table3.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "sources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "dataset", "method", "accuracy_percent", "source"))
        writer.writeheader()
        writer.writerows(sources)

    all_black = all(row["blackbox"] is not None and row["blackbox"] > 0 for row in rows)
    average = {}
    for key in headers[2:]:
        average[key] = (mean(row[key] / row["blackbox"] for row in rows)
                        if all_black and all(row[key] is not None for row in rows) else None)

    lines = [
        '<table>', '<thead>', '<tr><th rowspan="2">Model</th><th rowspan="2">Dataset</th>',
    ]
    lines[-1] += "".join(f'<th colspan="2">{html.escape(name)}</th>' for _, name in METHODS)
    lines[-1] += '<th rowspan="2">White-box</th><th rowspan="2">Black-box</th></tr>'
    lines.append('<tr>' + '<th>M<sub>obf</sub>-Based</th><th>Our Attack</th>' * len(METHODS) + '</tr>')
    lines += ['</thead>', '<tbody>']
    index = 0
    for _, label, _, datasets in MODELS:
        for offset, (_, display_dataset) in enumerate(datasets):
            row = rows[index]
            parts = ['<tr>']
            if offset == 0:
                parts.append(f'<th rowspan="{len(datasets)}">{html.escape(label)}</th>')
            parts.append(f'<td>{html.escape(display_dataset)}</td>')
            for method, _ in METHODS:
                parts.extend((f'<td>{cell(row[f"{method}_mobf"])}</td>',
                              f'<td>{cell(row[f"{method}_arrowmatch"])}</td>'))
            parts.extend((f'<td>{cell(row["whitebox"])}</td>', f'<td>{cell(row["blackbox"])}</td>', '</tr>'))
            lines.append(''.join(parts))
            index += 1
    lines.append('<tr><th colspan="2">Average</th>' + ''.join(
        f'<td>{average[key]:.2f}×</td>' if average[key] is not None else '<td>—</td>'
        for key in headers[2:]) + '</tr>')
    lines += ['</tbody>', '</table>', '',
              f'已填入 {sum(s["accuracy_percent"] is not None for s in sources)}/144 个数值。', '']
    (HERE / "table3.md").write_text("\n".join(lines))
    print(lines[-2], flush=True)


if __name__ == "__main__":
    main()
