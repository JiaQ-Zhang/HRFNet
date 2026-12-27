# -*- coding: utf-8 -*-
"""对比实验：在油分标签任务上训练 4 组对比模型各一次，并汇总评价结果。

深度模型：
	1. Dual-ResNet18
	2. Dual-CNN-ViT
	3. Dual-Cross-Attention（按给定 Concat 融合规格）
传统模型：
	4. RandomForest / LinearSVM（run_rf_svm.py）

结果目录：对比实验/results/油分标签/<模型名>/
汇总文件：对比实验/对比实验结果.csv / .json
"""

import copy
import csv
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = PROJECT_DIR.parent / "common"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
import training_module  # noqa: E402
from experiment_metrics import (  # noqa: E402
	latest_run_with_test_metrics,
	load_test_metrics,
	summarize_document,
)

DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
MAIN_RESULTS = PROJECT_DIR.parent / "1_六任务训练" / "results"
TASK = "油分标签"
OUTPUT_ROOT = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

DEEP_MODELS = (
	("Dual-ResNet18", MODELS_DIR / "dual_resnet18.py"),
	("Dual-CNN-ViT", MODELS_DIR / "dual_cnn_vit.py"),
	("Dual-Cross-Attention", MODELS_DIR / "dual_cross_attention.py"),
)

CONFIG_OVERRIDES = {
	"data_root": str(DATA_ROOT),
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


def run_deep_models():
	training_module.TARGET_COLUMNS = (TASK,)
	results = []
	for model_name, model_path in DEEP_MODELS:
		config = copy.deepcopy(training_module.CONFIG)
		config.update(CONFIG_OVERRIDES)
		config["model_path"] = str(model_path)
		config["run_name"] = model_name
		print(f"\n{'=' * 90}\n对比模型: {model_name}\n模型文件: {model_path}")
		try:
			result = training_module.train_task(TASK, config)
		except Exception as exc:  # noqa: BLE001
			print(f"[失败] {model_name}: {exc}")
			result = {
				"target_column": TASK,
				"run_name": model_name,
				"status": "failed",
				"error": str(exc),
			}
		results.append(result)
		training_module.append_global_summary(OUTPUT_ROOT, result)
	return results


def collect_comparison_rows():
	rows = []
	# 本文模型：取六任务训练中油分标签的最近一次完整 run
	our_run = latest_run_with_test_metrics(MAIN_RESULTS / TASK)
	if our_run is not None:
		document = load_test_metrics(our_run)
		summary = summarize_document(document)
		rows.append({
			"模型": "Our Model (HRFNet)",
			"类型": "本文模型",
			"run_dir": str(our_run),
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
		})

	for model_name in (
		"Dual-ResNet18",
		"Dual-CNN-ViT",
		"Dual-Cross-Attention",
		"RandomForest",
		"LinearSVM",
	):
		run_dir = OUTPUT_ROOT / TASK / model_name
		if not (run_dir / "test_metrics.json").is_file():
			print(f"跳过未完成模型: {model_name} ({run_dir})")
			continue
		document = load_test_metrics(run_dir)
		summary = summarize_document(document)
		rows.append({
			"模型": model_name,
			"类型": "深度对比模型" if model_name.startswith("Dual") else "传统模型",
			"run_dir": str(run_dir),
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
		})
	return rows


def write_summary(rows):
	path_csv = PROJECT_DIR / "对比实验结果.csv"
	fieldnames = (
		"模型",
		"类型",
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
	with path_csv.open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow({key: row.get(key, "") for key in fieldnames})
	with (PROJECT_DIR / "对比实验结果.json").open(
		"w", encoding="utf-8"
	) as output_file:
		json.dump(rows, output_file, ensure_ascii=False, indent=2, default=str)
	print(f"\n对比结果: {path_csv}")


def main():
	run_deep_models()
	print("\n开始 RF / SVM ...")
	import run_rf_svm

	run_rf_svm.run()
	rows = collect_comparison_rows()
	write_summary(rows)
	for row in rows:
		print(
			f"  {row['模型']}: OA={row['OA']:.4f}, AA={row['AA']:.4f}, "
			f"Kappa={row['Kappa']:.4f}, macro_F1={row['macro_F1']:.4f}"
		)


if __name__ == "__main__":
	main()
