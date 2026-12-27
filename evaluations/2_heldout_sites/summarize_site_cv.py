# -*- coding: utf-8 -*-
"""Q2：留出产地评估汇总（patch 级与叶级指标，对比原划分）。"""
import csv
import collections
import json
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "site_cv_results"
ORIGINAL_PRED_DIR = Path(r"F:\YMH\修改论文\数据\2_六任务指标\逐patch预测")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")


def kappa_of(confusion):
	confusion = np.asarray(confusion, dtype=np.float64)
	total = confusion.sum()
	if total <= 0:
		return 0.0
	observed = np.trace(confusion) / total
	expected = float(
		np.sum(confusion.sum(axis=1) * confusion.sum(axis=0)) / (total * total)
	)
	if expected >= 1.0:
		return 0.0
	return float((observed - expected) / (1.0 - expected))


def patch_and_leaf(path):
	with path.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	classes = sorted(
		{row["true_label"] for row in rows}
		| {row["predicted_label"] for row in rows}
	)
	index = {name: i for i, name in enumerate(classes)}
	matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
	for row in rows:
		matrix[index[row["true_label"]], index[row["predicted_label"]]] += 1
	patch_acc = int(np.trace(matrix)) / int(matrix.sum())
	kappa = kappa_of(matrix)
	f1s = []
	missing_classes = []
	for i, name in enumerate(classes):
		if matrix[i, :].sum() == 0:
			missing_classes.append(name)
			continue
		tp = matrix[i, i]
		fp = matrix[:, i].sum() - tp
		fn = matrix[i, :].sum() - tp
		p = tp / (tp + fp) if tp + fp else 0.0
		r = tp / (tp + fn) if tp + fn else 0.0
		f1s.append(2 * p * r / (p + r) if p + r else 0.0)
	macro_f1 = float(np.mean(f1s)) if f1s else 0.0

	grouped = collections.defaultdict(list)
	for row in rows:
		grouped[row["sample_id"]].append(
			(row["true_label"], row["predicted_label"])
		)
	leaf_correct = 0
	for _, votes in grouped.items():
		true_label = collections.Counter(v[0] for v in votes).most_common(1)[0][0]
		predicted = collections.Counter(v[1] for v in votes).most_common(1)[0][0]
		leaf_correct += true_label == predicted
	leaf_acc = leaf_correct / len(grouped)
	return {
		"patch数": len(rows),
		"叶数": len(grouped),
		"patch_ACC": patch_acc,
		"patch_Kappa": kappa,
		"patch_macro_F1": macro_f1,
		"叶级ACC": leaf_acc,
		"缺失类别": ",".join(missing_classes),
	}


def main():
	original = {}
	for task in TASKS:
		path = ORIGINAL_PRED_DIR / f"test_predictions_{task}.csv"
		if path.is_file():
			original[task] = patch_and_leaf(path)

	rows_out = []
	for task in TASKS:
		path = RESULTS_ROOT / task / "seed_42" / "test_predictions.csv"
		if not path.is_file():
			print(f"缺少: {path}")
			continue
		held = patch_and_leaf(path)
		orig = original.get(task)
		rows_out.append({
			"任务": task,
			"留出_测试叶数": held["叶数"],
			"留出_patch_ACC": round(held["patch_ACC"], 6),
			"留出_叶级ACC": round(held["叶级ACC"], 6),
			"留出_macro_F1(有样本类别)": round(held["patch_macro_F1"], 6),
			"留出_Kappa": round(held["patch_Kappa"], 6),
			"留出缺失类别": held["缺失类别"],
			"原划分_patch_ACC": round(orig["patch_ACC"], 6) if orig else "",
			"ΔACC_pp": (
				round((held["patch_ACC"] - orig["patch_ACC"]) * 100, 2)
				if orig else ""
			),
		})
		print(
			f"{task}: 留出产地 patchACC={held['patch_ACC'] * 100:.2f}% "
			f"叶级ACC={held['叶级ACC'] * 100:.2f}% macroF1={held['patch_macro_F1'] * 100:.2f}% "
			f"κ={held['patch_Kappa'] * 100:.2f}% 缺类=[{held['缺失类别']}]"
			+ (
				f" | 原划分 {orig['patch_ACC'] * 100:.2f}% "
				f"Δ={(held['patch_ACC'] - orig['patch_ACC']) * 100:+.2f}pp"
				if orig else ""
			)
		)

	fieldnames = (
		"任务", "留出_测试叶数", "留出_patch_ACC", "留出_叶级ACC",
		"留出_macro_F1(有样本类别)", "留出_Kappa", "留出缺失类别",
		"原划分_patch_ACC", "ΔACC_pp",
	)
	with (PROJECT_DIR / "留出产地评估结果.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows_out)
	print(f"\n已写入: {PROJECT_DIR / '留出产地评估结果.csv'}")


if __name__ == "__main__":
	main()
