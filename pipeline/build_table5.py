import csv
import html
from pathlib import Path
from statistics import mean

import build_table3

from config import TABLES as HERE


def percent(value):
    return f"{value:.2f}%" if value is not None else "—"


def ratio(value):
    return f"{value:.2f}×" if value is not None else "—"


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    recovered = build_table3.arrowmatch_lookup()
    rows = []
    for _, label, folder, datasets in build_table3.MODELS:
        for dataset, display_dataset in datasets:
            entries = [recovered.get((folder, dataset, method))
                       for method, _ in build_table3.METHODS]
            cloak = recovered.get((folder, dataset, "arrowcloak"))
            if any(entry is None for entry in entries) or cloak is None:
                raise ValueError(f"Missing ArrowMatch/ArrowCloak result: {folder}/{dataset}")
            best = min(entries, key=lambda entry: float(entry["accuracy_percent"]))
            black_path = (build_table3.BASELINES / folder / dataset / "blackbox_results.txt")
            black = build_table3.baseline_accuracy(black_path)
            cloak_accuracy = float(cloak["accuracy_percent"])
            best_accuracy = float(best["accuracy_percent"])
            rows.append({
                "model": label, "dataset": display_dataset,
                "arrowcloak_msur_percent": cloak_accuracy,
                "arrowcloak_rel_black": cloak_accuracy / black if black else None,
                "prior_best_msur_percent": best_accuracy,
                "prior_best_rel_black": best_accuracy / black if black else None,
                "prior_best_method": best["method"],
                "blackbox_percent": black,
                "arrowcloak_source": cloak["source"],
                "prior_best_source": best["source"],
                "blackbox_source": str(black_path.relative_to(build_table3.ROOT)) if black is not None else "",
            })
    if len(rows) != 12:
        raise ValueError(f"Expected 12 model/dataset rows, got {len(rows)}")
    with (HERE / "table5.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    cloak_average = mean(row["arrowcloak_msur_percent"] for row in rows)
    best_average = mean(row["prior_best_msur_percent"] for row in rows)
    black_complete = all(row["blackbox_percent"] is not None and row["blackbox_percent"] > 0
                         for row in rows)
    cloak_relative = mean(row["arrowcloak_rel_black"] for row in rows) if black_complete else None
    best_relative = mean(row["prior_best_rel_black"] for row in rows) if black_complete else None

    lines = [
        '<table>', '<thead>',
        '<tr><th rowspan="2">Model</th><th rowspan="2">Dataset</th>'
        '<th colspan="2">ARROWCLOAK</th><th colspan="2">Prior Best</th></tr>',
        '<tr><th>Msur</th><th>Rel.Black</th><th>Msur</th><th>Rel.Black</th></tr>',
        '</thead>', '<tbody>',
    ]
    index = 0
    for _, label, _, datasets in build_table3.MODELS:
        for offset, (_, display_dataset) in enumerate(datasets):
            row = rows[index]
            parts = ['<tr>']
            if offset == 0:
                parts.append(f'<th rowspan="{len(datasets)}">{html.escape(label)}</th>')
            parts.extend((f'<td>{html.escape(display_dataset)}</td>',
                          f'<td>{percent(row["arrowcloak_msur_percent"])}</td>',
                          f'<td>{ratio(row["arrowcloak_rel_black"])}</td>',
                          f'<td>{percent(row["prior_best_msur_percent"])}</td>',
                          f'<td>{ratio(row["prior_best_rel_black"])}</td>', '</tr>'))
            lines.append(''.join(parts))
            index += 1
    lines.append('<tr><th colspan="2">Average</th>'
                 f'<td>{percent(cloak_average)}</td><td>{ratio(cloak_relative)}</td>'
                 f'<td>{percent(best_average)}</td><td>{ratio(best_relative)}</td></tr>')
    lines += ['</tbody>', '</table>', '',
              f'已填入 {sum(row["blackbox_percent"] is not None for row in rows)}/12 个本地 Black-box 分母。', '']
    (HERE / "table5.md").write_text("\n".join(lines))
    print(lines[-2], flush=True)


if __name__ == "__main__":
    main()
