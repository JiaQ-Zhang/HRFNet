# -*- coding: utf-8 -*-
"""6_pca实验：各 k 的六任务池化指标（pooled ACC/Kappa/macro-F1）落盘。

读取：results/<任务>/kXX/seed_42/test_metrics.json
方法：六个任务的混淆矩阵拼成 21 类块对角阵，
      pooledACC = 对角线/总数；pooledK = 同一矩阵的 Cohen's κ；
      macroF1 = 21 个类别的 F1 等权平均。
输出：六任务pca池化结果.csv / .xlsx
"""

import csv
import json
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
K_VARIANTS = (20, 30, 40, 50, 60)


def main():
	# 每 k 的推理时间均值（六任务平均）
	time_mean = {}
	time_path = PROJECT_DIR / "推理时间_六任务.csv"
	if time_path.is_file():
		values_by_k = {}
		with time_path.open("r", encoding="utf-8-sig", newline="") as f:
			for row in csv.DictReader(f):
				values_by_k.setdefault(int(row["k"]), []).append(
					float(row["推理时间_ms"])
				)
		time_mean = {
			k: round(float(np.mean(values)), 3)
			for k, values in values_by_k.items()
		}

	rows = []
	for k in K_VARIANTS:
		confusions = []
		precisions = []
		recalls = []
		f1_values = []
		for task in TASKS:
			path = RESULTS_ROOT / task / f"k{k:02d}" / "seed_42" / "test_metrics.json"
			with path.open("r", encoding="utf-8") as f:
				document = json.load(f)
			confusions.append(np.asarray(document["confusion_matrix"]))
			for row in document["per_class"]:
				precisions.append(row["precision"])
				recalls.append(row["recall"])
				f1_values.append(row["f1"])
		class_count = sum(matrix.shape[0] for matrix in confusions)
		matrix = np.zeros((class_count, class_count), dtype=np.int64)
		offset = 0
		for block in confusions:
			n = block.shape[0]
			matrix[offset:offset + n, offset:offset + n] = block
			offset += n
		total = int(matrix.sum())
		acc = int(np.trace(matrix)) / total
		expected = float(
			np.sum(matrix.sum(axis=1) * matrix.sum(axis=0)) / (total * total)
		)
		kappa = (acc - expected) / (1 - expected) if expected < 1 else 0.0
		rows.append({
			"k": k,
			"macro_P": round(float(np.mean(precisions)), 6),
			"macro_R": round(float(np.mean(recalls)), 6),
			"macro_F1": round(float(np.mean(f1_values)), 6),
			"pooled_ACC": round(acc, 6),
			"pooled_Kappa": round(kappa, 6),
			"Kappa<=ACC": bool(kappa <= acc + 1e-9),
			"推理时间均值_ms": time_mean.get(k, ""),
			"测试patch总数": total,
		})
		print(
			f"k={k}: P={np.mean(precisions):.4f} R={np.mean(recalls):.4f} "
			f"F1={np.mean(f1_values):.4f} ACC={acc:.4f} κ={kappa:.4f} "
			f"t={time_mean.get(k, '')}ms"
		)

	fieldnames = (
		"k", "macro_P", "macro_R", "macro_F1", "pooled_ACC",
		"pooled_Kappa", "Kappa<=ACC", "推理时间均值_ms", "测试patch总数",
	)
	csv_path = PROJECT_DIR / "六任务pca池化结果_含时间.csv"
	with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)

	import openpyxl
	workbook = openpyxl.Workbook()
	worksheet = workbook.active
	worksheet.title = "池化(跨任务)"
	worksheet.append(list(fieldnames))
	for row in rows:
		worksheet.append([row.get(field, "") for field in fieldnames])

	# 追加逐任务×k 表（若存在）
	per_task_path = PROJECT_DIR / "六任务pca结果.csv"
	if per_task_path.is_file():
		with per_task_path.open("r", encoding="utf-8-sig", newline="") as f:
			per_task_rows = list(csv.DictReader(f))
		sheet2 = workbook.create_sheet("逐任务×k")
		per_task_fields = list(per_task_rows[0].keys())
		sheet2.append(per_task_fields)
		for row in per_task_rows:
			sheet2.append([row.get(field, "") for field in per_task_fields])
	xlsx_path = PROJECT_DIR / "六任务pca池化结果_含时间.xlsx"
	workbook.save(xlsx_path)

	print(f"已写入: {csv_path}")
	print(f"已写入: {xlsx_path}")


if __name__ == "__main__":
	main()
