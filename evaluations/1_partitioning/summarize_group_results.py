# -*- coding: utf-8 -*-
"""Q1：汇总组级划分训练的 patch 级与叶级指标，输出 组级划分结果.csv。"""
import csv
import collections
import glob
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results_group_split"
OUTPUT_PATH = PROJECT_DIR / "组级划分结果.csv"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")


def metrics_for(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    patch_correct = sum(
        1 for row in rows if row["true_label"] == row["predicted_label"]
    )
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(
            (row["true_label"], row["predicted_label"])
        )
    classes = sorted({row["true_label"] for row in rows})
    class_index = {name: i for i, name in enumerate(classes)}
    confusion = [[0] * len(classes) for _ in range(len(classes))]
    for _, votes in grouped.items():
        true_label = collections.Counter(v[0] for v in votes).most_common(1)[0][0]
        predicted = collections.Counter(v[1] for v in votes).most_common(1)[0][0]
        confusion[class_index[true_label]][class_index[predicted]] += 1
    total = sum(map(sum, confusion))
    correct = sum(confusion[i][i] for i in range(len(classes)))
    f1_values = []
    for i in range(len(classes)):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(len(classes))) - tp
        fn = sum(confusion[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    expected = sum(
        sum(confusion[i]) * sum(confusion[j][i] for j in range(len(classes)))
        for i in range(len(classes))
    ) / (total * total) if total else 0.0
    observed = correct / total if total else 0.0
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 0.0
    return {
        "patch数": len(rows),
        "patch级OA": patch_correct / len(rows),
        "叶数": len(grouped),
        "叶级ACC": observed,
        "叶级macro_F1": sum(f1_values) / len(f1_values),
        "叶级Kappa": kappa,
        "类别数": len(classes),
    }


def main():
    rows_out = []
    for task in TASKS:
        path = RESULTS_ROOT / task / "seed_42" / "test_predictions.csv"
        if not path.is_file():
            print(f"缺少: {path}")
            continue
        metrics = metrics_for(path)
        rows_out.append({
            "任务": task,
            "patch数": metrics["patch数"],
            "patch级OA": round(metrics["patch级OA"], 6),
            "叶数": metrics["叶数"],
            "叶级ACC": round(metrics["叶级ACC"], 6),
            "叶级macro_F1": round(metrics["叶级macro_F1"], 6),
            "叶级Kappa": round(metrics["叶级Kappa"], 6),
            "类别数": metrics["类别数"],
        })
        print(task, {k: round(v, 4) for k, v in metrics.items()})

    fieldnames = (
        "任务", "patch数", "patch级OA", "叶数", "叶级ACC",
        "叶级macro_F1", "叶级Kappa", "类别数",
    )
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"已写入: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
