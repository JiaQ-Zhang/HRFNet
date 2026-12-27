# -*- coding: utf-8 -*-
"""Q1：叶级指标（按叶片多数投票），从既有测试预测文件计算。

读取：F:\\YMH\\审稿意见\\1_六任务训练\\results\\<任务>\\<最新run>\\test_predictions.csv
输出：patch与叶级指标.csv（patch级OA vs 叶级ACC/macro-F1/kappa）

注意：叶级指标同样受"同叶patch跨集"影响（模型在训练集中见过同一片叶），
因此这些数字仍是被泄漏抬高的，仅作披露用途，不能作为泛化证据。
"""

import csv
import collections
import glob
from pathlib import Path

RESULTS_ROOT = Path(r"F:\YMH\审稿意见\1_六任务训练\results")
OUTPUT_PATH = Path(__file__).resolve().parent / "patch与叶级指标.csv"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")


def latest_run(task_dir):
    candidates = [
        path
        for path in Path(task_dir).iterdir()
        if path.is_dir() and (path / "test_predictions.csv").is_file()
    ]
    return max(candidates, key=lambda p: p.stat().st_mtime)


def leaf_metrics(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(
            (row["true_label"], row["predicted_label"])
        )
    classes = sorted({row["true_label"] for row in rows})
    class_index = {name: i for i, name in enumerate(classes)}
    confusion = [
        [0] * len(classes) for _ in range(len(classes))
    ]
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
            if precision + recall
            else 0.0
        )
    expected = sum(
        sum(confusion[i]) * sum(confusion[j][i] for j in range(len(classes)))
        for i in range(len(classes))
    ) / (total * total) if total else 0.0
    observed = correct / total if total else 0.0
    kappa = (
        (observed - expected) / (1 - expected) if expected < 1 else 0.0
    )
    patch_correct = sum(
        1 for row in rows if row["true_label"] == row["predicted_label"]
    )
    return {
        "patch_count": len(rows),
        "patch_oa": patch_correct / len(rows),
        "leaf_count": len(grouped),
        "leaf_acc": observed,
        "leaf_macro_f1": sum(f1_values) / len(f1_values),
        "leaf_kappa": kappa,
    }


def main():
    fieldnames = (
        "任务",
        "patch数",
        "patch级OA",
        "叶数",
        "叶级ACC",
        "叶级macro_F1",
        "叶级Kappa",
    )
    rows_out = []
    for task in TASKS:
        run_dir = latest_run(RESULTS_ROOT / task)
        metrics = leaf_metrics(run_dir / "test_predictions.csv")
        rows_out.append({
            "任务": task,
            "patch数": metrics["patch_count"],
            "patch级OA": round(metrics["patch_oa"], 6),
            "叶数": metrics["leaf_count"],
            "叶级ACC": round(metrics["leaf_acc"], 6),
            "叶级macro_F1": round(metrics["leaf_macro_f1"], 6),
            "叶级Kappa": round(metrics["leaf_kappa"], 6),
        })
        print(task, {k: round(v, 4) for k, v in metrics.items()})

    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"已写入: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
