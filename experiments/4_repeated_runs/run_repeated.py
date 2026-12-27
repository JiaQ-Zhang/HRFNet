# -*- coding: utf-8 -*-
"""重复实验：本文模型在油分标签任务上重复训练 10 次（按用户确认，原 100 次改为 10 次）。

每次记录：OA/ACC、AA、Kappa、macro/weighted/micro P/R/F1、测试 loss。
最后统计 10 次的均值、方差、标准差，并保存逐类指标的均值/方差。
"""

import copy
import csv
import json
import statistics
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = PROJECT_DIR.parent / "common"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
import training_module  # noqa: E402
from experiment_metrics import load_test_metrics, summarize_document  # noqa: E402


DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
TASK = "油分标签"
MODEL_PATH = Path(r"F:\YMH\yanye_11_23\model.py")
OUTPUT_ROOT = PROJECT_DIR / "results"
RUNS = 10
BASE_SEED = 42

CONFIG_OVERRIDES = {
	"data_root": str(DATA_ROOT),
	"model_path": str(MODEL_PATH),
	"output_root": str(OUTPUT_ROOT),
	"train_augment": False,
	"epochs": 100,
	"early_stopping_patience": 20,
	"monitor_metric": "val_macro_f1",
	"batch_size": 512,
	"eval_batch_size": 2048,
	"num_workers": 8,
	"hdr_channels": 30,
	"image_size": 16,
	"save_eval_predictions": True,
	"save_plots": True,
	"overwrite_run": False,
}


def run_all():
	training_module.TARGET_COLUMNS = (TASK,)
	results = []
	for run_index in range(RUNS):
		config = copy.deepcopy(training_module.CONFIG)
		config.update(CONFIG_OVERRIDES)
		config["run_name"] = f"run_{run_index:02d}"
		config["seed"] = BASE_SEED + run_index
		print(
			f"\n{'=' * 90}\n重复实验 {run_index + 1}/{RUNS} "
			f"(seed={config['seed']})\n{'=' * 90}"
		)
		try:
			result = training_module.train_task(TASK, config)
		except Exception as exc:  # noqa: BLE001
			print(f"[失败] run_{run_index:02d}: {exc}")
			result = {
				"target_column": TASK,
				"run_name": f"run_{run_index:02d}",
				"status": "failed",
				"error": str(exc),
			}
		results.append(result)
		training_module.append_global_summary(OUTPUT_ROOT, result)
	return results


def mean_std(values):
	values = [float(value) for value in values]
	if not values:
		return 0.0, 0.0
	if len(values) == 1:
		return values[0], 0.0
	return float(statistics.mean(values)), float(statistics.stdev(values))


def collect_runs():
	rows = []
	per_class_values = {}
	for run_index in range(RUNS):
		run_dir = OUTPUT_ROOT / TASK / f"run_{run_index:02d}"
		metrics_path = run_dir / "test_metrics.json"
		if not metrics_path.is_file():
			print(f"跳过缺失 run: {run_dir}")
			continue
		document = load_test_metrics(run_dir)
		summary = summarize_document(document)
		row = {
			"run": f"run_{run_index:02d}",
			"seed": BASE_SEED + run_index,
			"OA_ACC": summary["oa"],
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
		}
		rows.append(row)

		for class_row in document["per_class"]:
			class_name = str(class_row["class"])
			per_class_values.setdefault(class_name, []).append({
				"P": float(class_row["precision"]),
				"R": float(class_row["recall"]),
				"F1": float(class_row["f1"]),
				"ACC": float(class_row["recall"]),
				"support": int(class_row["support"]),
			})
	return rows, per_class_values


def write_outputs(rows, per_class_values):
	fieldnames = (
		"run",
		"seed",
		"OA_ACC",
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
	with (PROJECT_DIR / "重复实验结果.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow({key: row.get(key, "") for key in fieldnames})

	metric_keys = (
		"OA_ACC",
		"AA",
		"Kappa",
		"macro_P",
		"macro_R",
		"macro_F1",
		"weighted_F1",
		"micro_F1",
		"test_loss",
	)
	summary_rows = []
	summary_json = {"runs": len(rows), "metrics": {}, "per_class": {}}
	for key in metric_keys:
		values = [row[key] for row in rows]
		mean, std = mean_std(values)
		summary_rows.append({
			"指标": key,
			"均值": mean,
			"方差": std * std,
			"标准差": std,
			"最小值": min(values) if values else "",
			"最大值": max(values) if values else "",
			"样本数": len(values),
		})
		summary_json["metrics"][key] = {
			"mean": mean,
			"variance": std * std,
			"std": std,
			"min": min(values) if values else None,
			"max": max(values) if values else None,
			"n": len(values),
		}
	with (PROJECT_DIR / "重复实验均值方差.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as output_file:
		writer = csv.DictWriter(
			output_file,
			fieldnames=(
				"指标",
				"均值",
				"方差",
				"标准差",
				"最小值",
				"最大值",
				"样本数",
			),
		)
		writer.writeheader()
		writer.writerows(summary_rows)

	per_class_rows = []
	for class_name, values in sorted(per_class_values.items()):
		row = {"类别": class_name, "次数": len(values)}
		for metric in ("P", "R", "F1", "ACC"):
			metric_values = [value[metric] for value in values]
			mean, std = mean_std(metric_values)
			row[f"{metric}_均值"] = mean
			row[f"{metric}_方差"] = std * std
			row[f"{metric}_标准差"] = std
			summary_json["per_class"].setdefault(class_name, {})[metric] = {
				"mean": mean,
				"variance": std * std,
				"std": std,
				"n": len(metric_values),
			}
		per_class_rows.append(row)

	per_class_fieldnames = (
		"类别",
		"次数",
		"P_均值",
		"P_方差",
		"P_标准差",
		"R_均值",
		"R_方差",
		"R_标准差",
		"F1_均值",
		"F1_方差",
		"F1_标准差",
		"ACC_均值",
		"ACC_方差",
		"ACC_标准差",
	)
	with (PROJECT_DIR / "重复实验逐类均值方差.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as output_file:
		writer = csv.DictWriter(
			output_file, fieldnames=per_class_fieldnames
		)
		writer.writeheader()
		writer.writerows(per_class_rows)

	with (PROJECT_DIR / "重复实验汇总.json").open(
		"w", encoding="utf-8"
	) as output_file:
		json.dump(summary_json, output_file, ensure_ascii=False, indent=2)
	return summary_rows, per_class_rows


def main():
	run_all()
	rows, per_class_values = collect_runs()
	summary_rows, per_class_rows = write_outputs(rows, per_class_values)
	print("\n重复实验均值/方差:")
	for row in summary_rows:
		print(
			f"  {row['指标']}: mean={row['均值']:.6f}, "
			f"var={row['方差']:.8f}, std={row['标准差']:.6f}"
		)
	print(f"\n逐次结果: {PROJECT_DIR / '重复实验结果.csv'}")
	print(f"均值方差: {PROJECT_DIR / '重复实验均值方差.csv'}")
	print(f"逐类均值方差: {PROJECT_DIR / '重复实验逐类均值方差.csv'}")


if __name__ == "__main__":
	main()
