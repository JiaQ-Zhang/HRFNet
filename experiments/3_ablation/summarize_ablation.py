# -*- coding: utf-8 -*-
"""汇总 A0-A8（第三轮）多 seed 消融结果。

读取 results/<A_name>/油分标签/seed_42..46/test_metrics.json。
输出（简要版，多 seed 取平均值）：
	消融实验结果.csv / .json   —— A0-A8 各指标 5 seed 均值
	消融实验逐seed.csv         —— 每个 seed 的完整指标（留档）
	消融实验结果.xlsx          —— 汇总 / 逐seed / 参数量
"""

import csv
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = PROJECT_DIR.parent / "common"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_ROOT = PROJECT_DIR / "results"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
if str(MODELS_DIR) not in sys.path:
	sys.path.insert(0, str(MODELS_DIR))
from experiment_metrics import load_test_metrics, summarize_document  # noqa: E402


SEEDS = (42, 43, 44, 45, 46)
VARIANTS = (
	("A0_HRFNet", "A0：完整 HRFNet", "A0_HRFNet.py"),
	("A1_wo_MSC", "A1：w/o MultiScaleConv", "A1_wo_MSC.py"),
	("A2_wo_Res", "A2：w/o Residual", "A2_wo_Res.py"),
	("A3_wo_CA", "A3：w/o ChannelAttention", "A3_wo_CA.py"),
	("A4_wo_MSA", "A4：w/o Multi-Head Self-Attention", "A4_wo_MSA.py"),
	("A5_wo_Transformer", "A5：w/o Transformer", "A5_wo_Transformer.py"),
	("A6_wo_Fusion", "A6：w/o 复杂 Fusion", "A6_wo_Fusion.py"),
	("A7_HSI", "A7：仅 HSI 分支", "A7_HSI.py"),
	("A8_RGB", "A8：仅 RGB 分支", "A8_RGB.py"),
)


def mean_std(values):
	values = [float(value) for value in values]
	if not values:
		return 0.0, 0.0
	if len(values) == 1:
		return values[0], 0.0
	return float(statistics.mean(values)), float(statistics.stdev(values))


def model_params(model_filename):
	path = MODELS_DIR / model_filename
	spec = importlib.util.spec_from_file_location(
		f"param_check_{path.stem}", path
	)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	model = module.DualInputModel(num_classes=3, npy_in_channels=30)
	return int(sum(parameter.numel() for parameter in model.parameters()))


def main():
	per_seed_rows = []
	variant_metrics = {}

	for variant_name, label, model_filename in VARIANTS:
		variant_metrics[variant_name] = {}
		for seed in SEEDS:
			run_dir = RESULTS_ROOT / variant_name / "油分标签" / f"seed_{seed}"
			metrics_path = run_dir / "test_metrics.json"
			if not metrics_path.is_file():
				print(f"跳过缺失 run: {run_dir}")
				continue
			document = load_test_metrics(run_dir)
			summary = summarize_document(document)
			variant_metrics[variant_name][seed] = summary
			per_seed_rows.append({
				"变体": label,
				"目录名": variant_name,
				"seed": seed,
				"OA": summary["oa"],
				"AA": summary["aa"],
				"Kappa": summary["kappa"],
				"macro_P": summary["macro_precision"],
				"macro_R": summary["macro_recall"],
				"macro_F1": summary["macro_f1"],
				"weighted_F1": summary["weighted_f1"],
				"micro_F1": summary["micro_f1"],
				"test_loss": summary["loss"],
				"best_epoch": summary["best_epoch"],
				"run_dir": str(run_dir),
			})

	a0_oa = None
	a0_values = [
		summary["oa"] for summary in variant_metrics.get("A0_HRFNet", {}).values()
	]
	if a0_values:
		a0_oa = statistics.mean(a0_values)
	a0_params = model_params("A0_HRFNet.py")

	summary_rows = []
	for variant_name, label, model_filename in VARIANTS:
		seeds = variant_metrics.get(variant_name, {})
		if not seeds:
			continue
		by_seed = [
			row for row in per_seed_rows if row["目录名"] == variant_name
		]
		oa_values = [row["OA"] for row in by_seed]
		oa_mean, oa_std = mean_std(oa_values)
		aa_mean, _ = mean_std([row["AA"] for row in by_seed])
		kappa_mean, _ = mean_std([row["Kappa"] for row in by_seed])
		macro_f1_mean, _ = mean_std([row["macro_F1"] for row in by_seed])
		params = model_params(model_filename)
		delta = oa_mean - a0_oa if a0_oa is not None else ""
		summary_rows.append({
			"变体": label,
			"目录名": variant_name,
			"参数量": params,
			"OA_mean": oa_mean,
			"OA_std": oa_std,
			"AA_mean": aa_mean,
			"Kappa_mean": kappa_mean,
			"macro_F1_mean": macro_f1_mean,
			"OA_delta_vs_A0": delta,
			"runs": len(by_seed),
		})

	summary_fields = (
		"变体",
		"目录名",
		"参数量",
		"OA_mean",
		"OA_std",
		"AA_mean",
		"Kappa_mean",
		"macro_F1_mean",
		"OA_delta_vs_A0",
		"runs",
	)
	per_seed_fields = (
		"变体",
		"目录名",
		"seed",
		"OA",
		"AA",
		"Kappa",
		"macro_P",
		"macro_R",
		"macro_F1",
		"weighted_F1",
		"micro_F1",
		"test_loss",
		"best_epoch",
		"run_dir",
	)

	def write_csv(path, rows, fields):
		with Path(path).open("w", encoding="utf-8-sig", newline="") as output_file:
			writer = csv.DictWriter(output_file, fieldnames=fields)
			writer.writeheader()
			for row in rows:
				writer.writerow({key: row.get(key, "") for key in fields})

	write_csv(PROJECT_DIR / "消融实验结果.csv", summary_rows, summary_fields)
	write_csv(PROJECT_DIR / "消融实验逐seed.csv", per_seed_rows, per_seed_fields)

	param_rows = [
		{"变体": label, "目录名": variant_name, "参数量": model_params(model_filename)}
		for variant_name, label, model_filename in VARIANTS
	]
	write_csv(
		PROJECT_DIR / "消融实验参数量.csv",
		param_rows,
		("变体", "目录名", "参数量"),
	)

	with (PROJECT_DIR / "消融实验结果.json").open(
		"w", encoding="utf-8"
	) as output_file:
		json.dump(
			{
				"runs_per_variant": len(SEEDS),
				"summary": summary_rows,
				"per_seed": per_seed_rows,
				"parameters": param_rows,
			},
			output_file,
			ensure_ascii=False,
			indent=2,
			default=str,
		)

	# Excel
	workbook = openpyxl.Workbook()
	for sheet_index, (sheet_name, rows, fields) in enumerate(
		(
			("汇总", summary_rows, summary_fields),
			("逐seed", per_seed_rows, per_seed_fields),
			("参数量", param_rows, ("变体", "目录名", "参数量")),
		)
	):
		if sheet_index == 0:
			worksheet = workbook.active
			worksheet.title = sheet_name
		else:
			worksheet = workbook.create_sheet(sheet_name)
		worksheet.append(list(fields))
		for row in rows:
			worksheet.append([row.get(field, "") for field in fields])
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
			].width = min(max(10, length + 2), 60)
	workbook.save(PROJECT_DIR / "消融实验结果.xlsx")

	print(f"汇总: {PROJECT_DIR / '消融实验结果.csv'}")
	print(f"Excel: {PROJECT_DIR / '消融实验结果.xlsx'}")
	for row in summary_rows:
		delta = row["OA_delta_vs_A0"]
		delta_text = f"{delta:+.4f}" if isinstance(delta, (int, float)) else "N/A"
		print(
			f"  {row['变体']}: params={row['参数量']:,}, "
			f"OA={row['OA_mean']:.4f}±{row['OA_std']:.4f}, "
			f"ΔOA={delta_text}"
		)


if __name__ == "__main__":
	main()
