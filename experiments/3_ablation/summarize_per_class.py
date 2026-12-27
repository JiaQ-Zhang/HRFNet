# -*- coding: utf-8 -*-
"""汇总 5_消融实验3 的逐类 P/R/F1/ACC（跨 seed 均值±标准差）。

读取：results/<A名>/油分标签/seed_42..46/test_per_class.csv
输出：
	消融实验逐类均值方差.csv   —— A0-A8 × 油分3类的 P/R/F1/ACC 的 mean±std
	消融实验任务级均值.csv     —— A0-A8 任务级 macro P/R/F1、weighted F1 等 mean±std
	并把上述两张表追加进 消融实验结果.xlsx（新增两个 sheet）

约定：ACC_i = recall_i（类内正确率 = 该类的召回率）。
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
TASK = "油分标签"
SEEDS = (42, 43, 44, 45, 46)

VARIANTS = (
	("A0_HRFNet", "A0：完整 HRFNet"),
	("A1_wo_MSC", "A1：w/o MultiScaleConv"),
	("A2_wo_Res", "A2：w/o Residual"),
	("A3_wo_CA", "A3：w/o ChannelAttention"),
	("A4_wo_MSA", "A4：w/o Multi-Head Self-Attention"),
	("A5_wo_Transformer", "A5：w/o Transformer"),
	("A6_wo_Fusion", "A6：w/o 复杂 Fusion"),
	("A7_HSI", "A7：仅 HSI 分支"),
	("A8_RGB", "A8：仅 RGB 分支"),
)

PER_CLASS_FIELDS = (
	"变体", "目录名", "类别", "runs",
	"P_mean", "P_std", "R_mean", "R_std",
	"F1_mean", "F1_std", "ACC_mean", "ACC_std",
	"support_mean",
)

TASK_FIELDS = (
	"变体", "目录名", "runs",
	"OA_mean", "OA_std", "AA_mean", "AA_std", "Kappa_mean", "Kappa_std",
	"macro_P_mean", "macro_P_std",
	"macro_R_mean", "macro_R_std",
	"macro_F1_mean", "macro_F1_std",
	"weighted_F1_mean", "weighted_F1_std",
)


def mean_std(values):
	values = [float(value) for value in values]
	if not values:
		return 0.0, 0.0
	if len(values) == 1:
		return values[0], 0.0
	return statistics.mean(values), statistics.stdev(values)


def collect_per_class():
	data = defaultdict(lambda: defaultdict(list))
	for variant_name, label in VARIANTS:
		for seed in SEEDS:
			path = (
				RESULTS_ROOT / variant_name / TASK / f"seed_{seed}"
				/ "test_per_class.csv"
			)
			if not path.is_file():
				print(f"跳过缺失: {path}")
				continue
			with path.open("r", encoding="utf-8-sig", newline="") as f:
				rows = list(csv.DictReader(f))
			for row in rows:
				class_name = str(row["class"]).strip()
				bucket = data[(variant_name, class_name)]
				bucket["P"].append(float(row["precision"]))
				bucket["R"].append(float(row["recall"]))
				bucket["F1"].append(float(row["f1"]))
				bucket["ACC"].append(float(row["recall"]))  # ACC_i = R_i
				bucket["support"].append(int(row["support"]))
	return data


def collect_task_level():
	path = PROJECT_DIR / "消融实验逐seed.csv"
	if not path.is_file():
		return {}
	data = defaultdict(list)
	with path.open("r", encoding="utf-8-sig", newline="") as f:
		for row in csv.DictReader(f):
			key = row["目录名"]
			for metric in (
				"OA", "AA", "Kappa", "macro_P", "macro_R",
				"macro_F1", "weighted_F1",
			):
				data[(key, metric)].append(float(row[metric]))
	return data


def build_per_class_rows(per_class_data):
	rows = []
	for variant_name, label in VARIANTS:
		classes = sorted(
			{cls for (variant, cls) in per_class_data if variant == variant_name}
		)
		for class_name in classes:
			bucket = per_class_data[(variant_name, class_name)]
			p_mean, p_std = mean_std(bucket["P"])
			r_mean, r_std = mean_std(bucket["R"])
			f1_mean, f1_std = mean_std(bucket["F1"])
			acc_mean, acc_std = mean_std(bucket["ACC"])
			support_mean, _ = mean_std(bucket["support"])
			rows.append({
				"变体": label,
				"目录名": variant_name,
				"类别": class_name,
				"runs": len(bucket["P"]),
				"P_mean": round(p_mean, 6),
				"P_std": round(p_std, 6),
				"R_mean": round(r_mean, 6),
				"R_std": round(r_std, 6),
				"F1_mean": round(f1_mean, 6),
				"F1_std": round(f1_std, 6),
				"ACC_mean": round(acc_mean, 6),
				"ACC_std": round(acc_std, 6),
				"support_mean": round(support_mean, 1),
			})
	return rows


def build_task_rows(task_data):
	rows = []
	for variant_name, label in VARIANTS:
		values = {metric: mean_std(task_data.get((variant_name, metric), [])) for metric in (
			"OA", "AA", "Kappa", "macro_P", "macro_R", "macro_F1", "weighted_F1",
		)}
		n_runs = len(task_data.get((variant_name, "OA"), []))
		if n_runs == 0:
			continue
		rows.append({
			"变体": label,
			"目录名": variant_name,
			"runs": n_runs,
			"OA_mean": round(values["OA"][0], 6),
			"OA_std": round(values["OA"][1], 6),
			"AA_mean": round(values["AA"][0], 6),
			"AA_std": round(values["AA"][1], 6),
			"Kappa_mean": round(values["Kappa"][0], 6),
			"Kappa_std": round(values["Kappa"][1], 6),
			"macro_P_mean": round(values["macro_P"][0], 6),
			"macro_P_std": round(values["macro_P"][1], 6),
			"macro_R_mean": round(values["macro_R"][0], 6),
			"macro_R_std": round(values["macro_R"][1], 6),
			"macro_F1_mean": round(values["macro_F1"][0], 6),
			"macro_F1_std": round(values["macro_F1"][1], 6),
			"weighted_F1_mean": round(values["weighted_F1"][0], 6),
			"weighted_F1_std": round(values["weighted_F1"][1], 6),
		})
	return rows


def write_csv(path, rows, fields):
	with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fields)
		writer.writeheader()
		for row in rows:
			writer.writerow({key: row.get(key, "") for key in fields})


def style_sheet(worksheet):
	header_fill = PatternFill("solid", fgColor="D9EAF7")
	for cell in worksheet[1]:
		cell.font = Font(bold=True)
		cell.fill = header_fill
		cell.alignment = Alignment(horizontal="center", vertical="center")
	worksheet.freeze_panes = "A2"
	worksheet.auto_filter.ref = worksheet.dimensions
	for column in worksheet.columns:
		length = max(
			len(str(cell.value)) if cell.value is not None else 0
			for cell in column
		)
		worksheet.column_dimensions[
			get_column_letter(column[0].column)
		].width = min(max(10, length + 2), 40)


def append_to_excel(per_class_rows, task_rows):
	path = PROJECT_DIR / "消融实验结果.xlsx"
	workbook = openpyxl.load_workbook(path)
	for sheet_name, rows, fields in (
		("逐类均值方差", per_class_rows, PER_CLASS_FIELDS),
		("任务级均值", task_rows, TASK_FIELDS),
	):
		if sheet_name in workbook.sheetnames:
			del workbook[sheet_name]
		worksheet = workbook.create_sheet(sheet_name)
		worksheet.append(list(fields))
		for row in rows:
			worksheet.append([row.get(field, "") for field in fields])
		style_sheet(worksheet)
	try:
		workbook.save(path)
		saved_path = path
	except PermissionError:
		# 原文件被 Excel 等程序占用时，另存副本。
		saved_path = PROJECT_DIR / "消融实验结果_含逐类.xlsx"
		workbook.save(saved_path)
	print(f"Excel: {saved_path}")


def main():
	per_class_data = collect_per_class()
	task_data = collect_task_level()
	per_class_rows = build_per_class_rows(per_class_data)
	task_rows = build_task_rows(task_data)

	write_csv(
		PROJECT_DIR / "消融实验逐类均值方差.csv",
		per_class_rows,
		PER_CLASS_FIELDS,
	)
	write_csv(
		PROJECT_DIR / "消融实验任务级均值.csv",
		task_rows,
		TASK_FIELDS,
	)
	if (PROJECT_DIR / "消融实验结果.xlsx").is_file():
		append_to_excel(per_class_rows, task_rows)

	print(f"逐类行数: {len(per_class_rows)}; 任务级行数: {len(task_rows)}")
	print("输出:")
	print(f"  {PROJECT_DIR / '消融实验逐类均值方差.csv'}")
	print(f"  {PROJECT_DIR / '消融实验任务级均值.csv'}")
	for row in per_class_rows:
		print(
			f"  {row['目录名']} {row['类别']}: "
			f"P={row['P_mean'] * 100:.2f}±{row['P_std'] * 100:.2f}, "
			f"R={row['R_mean'] * 100:.2f}±{row['R_std'] * 100:.2f}, "
			f"F1={row['F1_mean'] * 100:.2f}±{row['F1_std'] * 100:.2f}, "
			f"ACC={row['ACC_mean'] * 100:.2f}±{row['ACC_std'] * 100:.2f}"
		)


if __name__ == "__main__":
	main()
