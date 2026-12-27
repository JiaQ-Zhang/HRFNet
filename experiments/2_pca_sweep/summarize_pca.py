# -*- coding: utf-8 -*-
"""6_pca实验（六任务版）：汇总每任务 × 每 k 的 ACC/macro-P/macro-R/macro-F1/Kappa/推理时间。

输出：六任务pca结果.csv / .xlsx，以及每任务 ACC 随 k 变化的六宫格图。
"""

import csv
import json
import statistics
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
K_VARIANTS = (20, 30, 40, 50, 60)


def kappa_from_confusion(confusion):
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


def main():
	time_map = {}
	time_path = PROJECT_DIR / "推理时间_六任务.csv"
	if time_path.is_file():
		with time_path.open("r", encoding="utf-8-sig", newline="") as f:
			for row in csv.DictReader(f):
				time_map[(row["任务"], int(row["k"]))] = float(row["推理时间_ms"])

	rows = []
	for task in TASKS:
		for k in K_VARIANTS:
			metrics_path = (
				RESULTS_ROOT / task / f"k{k:02d}" / "seed_42" / "test_metrics.json"
			)
			if not metrics_path.is_file():
				print(f"{task} k={k}: 缺少 test_metrics.json，跳过")
				continue
			with metrics_path.open("r", encoding="utf-8") as f:
				document = json.load(f)
			confusion = np.asarray(document["confusion_matrix"])
			total = int(confusion.sum())
			acc = int(np.trace(confusion)) / total
			kappa = kappa_from_confusion(confusion)
			macro_p = statistics.mean(row["precision"] for row in document["per_class"])
			macro_r = statistics.mean(row["recall"] for row in document["per_class"])
			macro_f1 = statistics.mean(row["f1"] for row in document["per_class"])
			rows.append({
				"任务": task,
				"k": k,
				"ACC": round(acc, 6),
				"macro_P": round(macro_p, 6),
				"macro_R": round(macro_r, 6),
				"macro_F1": round(macro_f1, 6),
				"Kappa": round(kappa, 6),
				"推理时间_ms": time_map.get((task, k), ""),
			})

	fieldnames = (
		"任务", "k", "ACC", "macro_P", "macro_R", "macro_F1", "Kappa", "推理时间_ms",
	)
	with (PROJECT_DIR / "六任务pca结果.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)

	# xlsx
	import openpyxl
	workbook = openpyxl.Workbook()
	worksheet = workbook.active
	worksheet.title = "六任务pca结果"
	worksheet.append(list(fieldnames))
	for row in rows:
		worksheet.append([row.get(field, "") for field in fieldnames])
	workbook.save(PROJECT_DIR / "六任务pca结果.xlsx")

	# 六宫格图
	if rows:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt

		plt.rcParams["font.sans-serif"] = [
			"Microsoft YaHei", "SimHei", "DejaVu Sans"
		]
		plt.rcParams["axes.unicode_minus"] = False

		figure, axes = plt.subplots(2, 3, figsize=(15, 8))
		for axis, task in zip(axes.flat, TASKS):
			task_rows = [r for r in rows if r["任务"] == task]
			ks = [r["k"] for r in task_rows]
			accs = [r["ACC"] * 100 for r in task_rows]
			f1s = [r["macro_F1"] * 100 for r in task_rows]
			axis.plot(ks, accs, "o-", label="ACC")
			axis.plot(ks, f1s, "s--", label="macro-F1")
			axis.set_title(task)
			axis.set_xlabel("k")
			axis.set_ylabel("test (%)")
			axis.grid(True, alpha=0.3)
			axis.legend()
		figure.tight_layout()
		figure.savefig(PROJECT_DIR / "pca_results_六任务.png", dpi=150)
		plt.close(figure)
		print(f"图: {PROJECT_DIR / 'pca_results_六任务.png'}")

	print(f"已写入: {PROJECT_DIR / '六任务pca结果.csv'}")
	for row in rows:
		print(
			f"  {row['任务']} k={row['k']}: ACC={row['ACC'] * 100:.2f}% "
			f"P={row['macro_P'] * 100:.2f}% R={row['macro_R'] * 100:.2f}% "
			f"F1={row['macro_F1'] * 100:.2f}% κ={row['Kappa'] * 100:.2f}% "
			f"t={row['推理时间_ms']}ms"
		)


if __name__ == "__main__":
	main()
