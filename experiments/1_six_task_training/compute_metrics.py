# -*- coding: utf-8 -*-
"""汇总 6 个分类任务的指标：逐类 P/R/F1/ACC、逐任务 P/R/F1/ACC、整体 OA/AA/Kappa。

读取：
	1_六任务训练/results/<任务>/<最新 run>/test_predictions.csv
	1_六任务训练/results/<任务>/<最新 run>/test_metrics.json

输出：
	六任务指标汇总.xlsx
	逐任务指标.csv
	逐类指标.csv
	整体指标.csv
	整体指标.json
	指标汇总说明.md
"""

import csv
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
TASKS = (
	"颜色类别",
	"成熟度标签",
	"结构标签",
	"身份标签",
	"油分标签",
	"色度标签",
)


def latest_run_dir(task):
	task_dir = RESULTS_ROOT / task
	if not task_dir.is_dir():
		return None
	candidates = [
		path
		for path in task_dir.iterdir()
		if path.is_dir()
		and (path / "test_predictions.csv").is_file()
		and (path / "test_metrics.json").is_file()
	]
	if not candidates:
		return None
	return max(candidates, key=lambda path: path.stat().st_mtime)


def read_predictions(path):
	with path.open("r", encoding="utf-8-sig", newline="") as input_file:
		rows = list(csv.DictReader(input_file))
	targets = np.asarray([int(row["true_index"]) for row in rows], dtype=np.int64)
	predictions = np.asarray(
		[int(row["predicted_index"]) for row in rows], dtype=np.int64
	)
	return rows, targets, predictions


def confusion_matrix(targets, predictions, class_count):
	matrix = np.zeros((class_count, class_count), dtype=np.int64)
	for target, prediction in zip(targets, predictions):
		matrix[int(target), int(prediction)] += 1
	return matrix


def metrics_from_confusion(matrix):
	matrix = np.asarray(matrix, dtype=np.int64)
	total = int(matrix.sum())
	correct = int(np.trace(matrix))
	class_count = matrix.shape[0]
	per_class = []
	for index in range(class_count):
		tp = int(matrix[index, index])
		fp = int(matrix[:, index].sum() - tp)
		fn = int(matrix[index, :].sum() - tp)
		support = int(matrix[index, :].sum())
		precision = tp / (tp + fp) if tp + fp else 0.0
		recall = tp / (tp + fn) if tp + fn else 0.0
		f1 = (
			2 * precision * recall / (precision + recall)
			if precision + recall
			else 0.0
		)
		per_class.append({
			"support": support,
			"tp": tp,
			"fp": fp,
			"fn": fn,
			"precision": float(precision),
			"recall": float(recall),
			"f1": float(f1),
			"acc": float(recall),
		})
	oa = correct / total if total else 0.0
	pe = float(
		np.sum(matrix.sum(axis=1) * matrix.sum(axis=0)) / (total * total)
	) if total else 0.0
	kappa = (oa - pe) / (1 - pe) if (1 - pe) > 0 else 0.0
	macro_p = float(np.mean([row["precision"] for row in per_class]))
	macro_r = float(np.mean([row["recall"] for row in per_class]))
	macro_f1 = float(np.mean([row["f1"] for row in per_class]))
	weighted_p = (
		sum(row["precision"] * row["support"] for row in per_class) / total
		if total
		else 0.0
	)
	weighted_r = (
		sum(row["recall"] * row["support"] for row in per_class) / total
		if total
		else 0.0
	)
	weighted_f1 = (
		sum(row["f1"] * row["support"] for row in per_class) / total
		if total
		else 0.0
	)
	aa = float(np.mean([row["recall"] for row in per_class]))
	return {
		"n": total,
		"classes": class_count,
		"oa": float(oa),
		"aa": aa,
		"kappa": float(kappa),
		"micro_precision": float(oa),
		"micro_recall": float(oa),
		"micro_f1": float(oa),
		"macro_precision": macro_p,
		"macro_recall": macro_r,
		"macro_f1": macro_f1,
		"weighted_precision": float(weighted_p),
		"weighted_recall": float(weighted_r),
		"weighted_f1": float(weighted_f1),
		"per_class": per_class,
		"confusion_matrix": matrix,
	}


def build_all_task_metrics():
	task_results = OrderedDict()
	for task in TASKS:
		run_dir = latest_run_dir(task)
		if run_dir is None:
			raise FileNotFoundError(f"{task} 没有找到含 test_predictions.csv 的 run")
		with (run_dir / "test_metrics.json").open("r", encoding="utf-8") as json_file:
			document = json.load(json_file)
		class_names = [str(name) for name in document["class_names"]]
		rows, targets, predictions = read_predictions(
			run_dir / "test_predictions.csv"
		)
		class_count = len(class_names)
		matrix = confusion_matrix(targets, predictions, class_count)
		metrics = metrics_from_confusion(matrix)
		task_results[task] = {
			"run_dir": run_dir,
			"class_names": class_names,
			"targets": targets,
			"predictions": predictions,
			"metrics": metrics,
			"rows": rows,
		}
	return task_results


def build_per_class_rows(task_results):
	rows = []
	for task, result in task_results.items():
		class_names = result["class_names"]
		metrics = result["metrics"]
		for index, class_name in enumerate(class_names):
			per_class = metrics["per_class"][index]
			rows.append({
				"任务": task,
				"类别": class_name,
				"support": per_class["support"],
				"TP": per_class["tp"],
				"FP": per_class["fp"],
				"FN": per_class["fn"],
				"P": per_class["precision"],
				"R": per_class["recall"],
				"F1": per_class["f1"],
				"ACC": per_class["acc"],
			})
	return rows


def build_task_rows(task_results):
	rows = []
	for task, result in task_results.items():
		metrics = result["metrics"]
		rows.append({
			"任务": task,
			"run_dir": str(result["run_dir"]),
			"样本数": metrics["n"],
			"类别数": metrics["classes"],
			"OA": metrics["oa"],
			"AA": metrics["aa"],
			"Kappa": metrics["kappa"],
			"macro_P": metrics["macro_precision"],
			"macro_R": metrics["macro_recall"],
			"macro_F1": metrics["macro_f1"],
			"weighted_P": metrics["weighted_precision"],
			"weighted_R": metrics["weighted_recall"],
			"weighted_F1": metrics["weighted_f1"],
			"micro_P": metrics["micro_precision"],
			"micro_R": metrics["micro_recall"],
			"micro_F1": metrics["micro_f1"],
			"micro_ACC": metrics["oa"],
		})
	return rows


def build_overall_metrics(task_results):
	all_targets = []
	all_predictions = []
	global_labels = {}
	global_class_names = []
	for task in TASKS:
		result = task_results[task]
		for class_index, class_name in enumerate(result["class_names"]):
			key = (task, class_index)
			global_labels[key] = len(global_class_names)
			global_class_names.append(f"{task}:{class_name}")
		for target, prediction in zip(result["targets"], result["predictions"]):
			all_targets.append(global_labels[(task, int(target))])
			all_predictions.append(global_labels[(task, int(prediction))])

	global_matrix = confusion_matrix(
		np.asarray(all_targets),
		np.asarray(all_predictions),
		len(global_class_names),
	)
	global_metrics = metrics_from_confusion(global_matrix)

	task_macro_metrics = {
		"P": float(np.mean([task_results[task]["metrics"]["macro_precision"] for task in TASKS])),
		"R": float(np.mean([task_results[task]["metrics"]["macro_recall"] for task in TASKS])),
		"F1": float(np.mean([task_results[task]["metrics"]["macro_f1"] for task in TASKS])),
		"ACC": float(np.mean([task_results[task]["metrics"]["oa"] for task in TASKS])),
	}
	class_macro_metrics = {
		"P": global_metrics["macro_precision"],
		"R": global_metrics["macro_recall"],
		"F1": global_metrics["macro_f1"],
		"ACC": global_metrics["aa"],
	}
	task_kappa_mean = float(
		np.mean([task_results[task]["metrics"]["kappa"] for task in TASKS])
	)
	return {
		"n": int(len(all_targets)),
		"classes": int(len(global_class_names)),
		"oa": global_metrics["oa"],
		"aa_task": float(np.mean([task_results[task]["metrics"]["aa"] for task in TASKS])),
		"aa_class": global_metrics["aa"],
		"kappa_global": global_metrics["kappa"],
		"kappa_mean_task": task_kappa_mean,
		"micro_P": global_metrics["micro_precision"],
		"micro_R": global_metrics["micro_recall"],
		"micro_F1": global_metrics["micro_f1"],
		"macro_P": global_metrics["macro_precision"],
		"macro_R": global_metrics["macro_recall"],
		"macro_F1": global_metrics["macro_f1"],
		"weighted_P": global_metrics["weighted_precision"],
		"weighted_R": global_metrics["weighted_recall"],
		"weighted_F1": global_metrics["weighted_f1"],
		"task_macro_P": task_macro_metrics["P"],
		"task_macro_R": task_macro_metrics["R"],
		"task_macro_F1": task_macro_metrics["F1"],
		"task_macro_ACC": task_macro_metrics["ACC"],
		"class_macro_P": class_macro_metrics["P"],
		"class_macro_R": class_macro_metrics["R"],
		"class_macro_F1": class_macro_metrics["F1"],
		"class_macro_ACC": class_macro_metrics["ACC"],
		"global_class_names": global_class_names,
		"global_confusion_matrix": global_matrix.tolist(),
	}


def write_csv(path, rows, fieldnames):
	with Path(path).open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def style_sheet(worksheet, widths):
	header_fill = PatternFill("solid", fgColor="D9EAF7")
	for cell in worksheet[1]:
		cell.font = Font(bold=True)
		cell.fill = header_fill
		cell.alignment = Alignment(horizontal="center", vertical="center")
	worksheet.freeze_panes = "A2"
	worksheet.auto_filter.ref = worksheet.dimensions
	for index, width in enumerate(widths, start=1):
		worksheet.column_dimensions[get_column_letter(index)].width = width


def write_excel(path, task_rows, per_class_rows, overall_rows):
	workbook = openpyxl.Workbook()
	first = True
	for sheet_name, rows, widths in (
		("逐任务指标", task_rows, [14, 50, 10, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]),
		("逐类指标", per_class_rows, [14, 14, 10, 8, 8, 8, 10, 10, 10, 10]),
		("整体指标", overall_rows, [22, 16, 100]),
	):
		if first:
			worksheet = workbook.active
			worksheet.title = sheet_name
			first = False
		else:
			worksheet = workbook.create_sheet(sheet_name)
		headers = list(rows[0].keys()) if rows else ["空"]
		worksheet.append(headers)
		for row in rows:
			worksheet.append([row.get(header, "") for header in headers])
		style_sheet(worksheet, widths)
	workbook.save(path)


def write_markdown(path, task_rows, overall, overall_rows):
	with Path(path).open("w", encoding="utf-8") as output_file:
		output_file.write("# 六任务指标汇总\n\n")
		output_file.write("## 逐任务指标\n\n")
		output_file.write("| 任务 | 样本数 | 类别数 | OA | AA | Kappa | macro P | macro R | macro F1 | weighted F1 |\n")
		output_file.write("|---|---|---|---|---|---|---|---|---|---|\n")
		for row in task_rows:
			output_file.write(
				f"| {row['任务']} | {row['样本数']} | {row['类别数']} | "
				f"{row['OA']:.4f} | {row['AA']:.4f} | {row['Kappa']:.4f} | "
				f"{row['macro_P']:.4f} | {row['macro_R']:.4f} | "
				f"{row['macro_F1']:.4f} | {row['weighted_F1']:.4f} |\n"
			)
		output_file.write("\n## 整体指标\n\n")
		output_file.write("| 指标 | 数值 | 定义 |\n|---|---|---|\n")
		for row in overall_rows:
			output_file.write(
				f"| {row['指标']} | {row['数值']} | {row['定义']} |\n"
			)


def main():
	task_results = build_all_task_metrics()
	per_class_rows = build_per_class_rows(task_results)
	task_rows = build_task_rows(task_results)
	overall = build_overall_metrics(task_results)

	overall_rows = [
		{"指标": "Overall OA", "数值": overall["oa"], "定义": "6个任务测试集总正确数 / 总样本数"},
		{"指标": "Overall AA (task mean)", "数值": overall["aa_task"], "定义": "6个任务 AA 的等权平均"},
		{"指标": "Overall AA (class mean)", "数值": overall["aa_class"], "定义": "所有任务所有类别 Recall 的等权平均"},
		{"指标": "Overall Kappa (global)", "数值": overall["kappa_global"], "定义": "把(任务,类别)作为全局标签后在合并预测上计算 Kappa"},
		{"指标": "Overall Kappa (task mean)", "数值": overall["kappa_mean_task"], "定义": "6个任务 Kappa 的等权平均"},
		{"指标": "Overall micro P", "数值": overall["micro_P"], "定义": "合并所有任务后的 micro precision（单标签=OA）"},
		{"指标": "Overall micro R", "数值": overall["micro_R"], "定义": "合并所有任务后的 micro recall（单标签=OA）"},
		{"指标": "Overall micro F1", "数值": overall["micro_F1"], "定义": "合并所有任务后的 micro F1（单标签=OA）"},
		{"指标": "Overall macro P", "数值": overall["macro_P"], "定义": "所有任务所有类别 P 的等权平均"},
		{"指标": "Overall macro R", "数值": overall["macro_R"], "定义": "所有任务所有类别 R 的等权平均"},
		{"指标": "Overall macro F1", "数值": overall["macro_F1"], "定义": "所有任务所有类别 F1 的等权平均"},
		{"指标": "Overall weighted P", "数值": overall["weighted_P"], "定义": "按各类 support 加权平均 P"},
		{"指标": "Overall weighted R", "数值": overall["weighted_R"], "定义": "按各类 support 加权平均 R"},
		{"指标": "Overall weighted F1", "数值": overall["weighted_F1"], "定义": "按各类 support 加权平均 F1"},
		{"指标": "Task-mean macro P", "数值": overall["task_macro_P"], "定义": "6个任务各自的 macro P 再等权平均"},
		{"指标": "Task-mean macro R", "数值": overall["task_macro_R"], "定义": "6个任务各自的 macro R 再等权平均"},
		{"指标": "Task-mean macro F1", "数值": overall["task_macro_F1"], "定义": "6个任务各自的 macro F1 再等权平均"},
		{"指标": "Task-mean ACC (OA)", "数值": overall["task_macro_ACC"], "定义": "6个任务各自的 OA 再等权平均"},
		{"指标": "Class-mean P", "数值": overall["class_macro_P"], "定义": "所有任务所有类别 P 的等权平均"},
		{"指标": "Class-mean R", "数值": overall["class_macro_R"], "定义": "所有任务所有类别 R 的等权平均"},
		{"指标": "Class-mean F1", "数值": overall["class_macro_F1"], "定义": "所有任务所有类别 F1 的等权平均"},
		{"指标": "Class-mean ACC", "数值": overall["class_macro_ACC"], "定义": "所有类别 Recall 的等权平均"},
	]

	write_csv(PROJECT_DIR / "逐任务指标.csv", task_rows, list(task_rows[0].keys()))
	write_csv(PROJECT_DIR / "逐类指标.csv", per_class_rows, list(per_class_rows[0].keys()))
	write_csv(PROJECT_DIR / "整体指标.csv", overall_rows, ["指标", "数值", "定义"])
	with (PROJECT_DIR / "整体指标.json").open("w", encoding="utf-8") as output_file:
		json.dump(overall, output_file, ensure_ascii=False, indent=2)
	write_excel(
		PROJECT_DIR / "六任务指标汇总.xlsx",
		task_rows,
		per_class_rows,
		overall_rows,
	)
	write_markdown(
		PROJECT_DIR / "指标汇总说明.md",
		task_rows,
		overall,
		overall_rows,
	)

	print(f"逐任务指标: {len(task_rows)} 行")
	print(f"逐类指标: {len(per_class_rows)} 行")
	print(f"整体指标: {len(overall_rows)} 行")
	print(f"输出目录: {PROJECT_DIR}")


if __name__ == "__main__":
	main()
