# -*- coding: utf-8 -*-
"""A0-A8 消融实验（第三轮，直接移除语义）：每个变体在油分标签上跑 5 个 seed（42-46）。

结果写入 5_消融实验3/results/<A_name>/油分标签/seed_XX/。
模型入口在 5_消融实验3/models/A0-A8*.py，统一由 ablation_models.py 实现。
"""

import copy
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = PROJECT_DIR.parent / "common"
MODELS_DIR = PROJECT_DIR / "models"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
if str(MODELS_DIR) not in sys.path:
	sys.path.insert(0, str(MODELS_DIR))
import training_module  # noqa: E402


DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
TASK = "油分标签"
OUTPUT_ROOT = PROJECT_DIR / "results"
SEEDS = (42, 43, 44, 45, 46)

VARIANTS = (
	("A0_HRFNet", "A0_HRFNet.py", "A0：完整 HRFNet"),
	("A1_wo_MSC", "A1_wo_MSC.py", "A1：直接移除 MultiScaleConv"),
	("A2_wo_Res", "A2_wo_Res.py", "A2：直接移除 Residual"),
	("A3_wo_CA", "A3_wo_CA.py", "A3：直接移除 ChannelAttention"),
	("A4_wo_MSA", "A4_wo_MSA.py", "A4：直接移除 Multi-Head Self-Attention"),
	("A5_wo_Transformer", "A5_wo_Transformer.py", "A5：直接移除 Transformer 编码器"),
	("A6_wo_Fusion", "A6_wo_Fusion.py", "A6：直接移除多层 Fusion"),
	("A7_HSI", "A7_HSI.py", "A7：仅 HSI 分支"),
	("A8_RGB", "A8_RGB.py", "A8：仅 RGB 分支"),
)

BASE_CONFIG = {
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


def main():
	OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
	training_module.TARGET_COLUMNS = (TASK,)
	all_results = []

	for variant_name, model_filename, description in VARIANTS:
		model_path = MODELS_DIR / model_filename
		if not model_path.is_file():
			raise FileNotFoundError(model_path)
		for seed in SEEDS:
			config = copy.deepcopy(training_module.CONFIG)
			config.update(BASE_CONFIG)
			config["output_root"] = str(OUTPUT_ROOT / variant_name)
			config["model_path"] = str(model_path)
			config["run_name"] = f"seed_{seed}"
			config["seed"] = seed
			run_dir = Path(config["output_root"]) / TASK / config["run_name"]
			if run_dir.exists():
				if (run_dir / "test_metrics.json").is_file():
					print(f"跳过已完成: {run_dir}", flush=True)
					continue
				shutil.rmtree(run_dir)
			print(
				f"\n{'=' * 90}\n{description} | seed={seed}\n"
				f"model={model_path}\n{'=' * 90}",
				flush=True,
			)
			try:
				result = training_module.train_task(TASK, config)
			except Exception as exc:  # noqa: BLE001
				print(f"[失败] {variant_name} seed={seed}: {exc}", flush=True)
				result = {
					"target_column": TASK,
					"run_name": f"seed_{seed}",
					"status": "failed",
					"error": str(exc),
					"run_dir": "",
				}
			all_results.append({
				"variant": variant_name,
				"seed": seed,
				**result,
			})
			training_module.append_global_summary(
				Path(config["output_root"]), result
			)

	print("\n全部 A0-A8（第三轮）训练结束")
	for row in all_results:
		print(
			f"  {row['variant']} seed={row['seed']}: {row.get('status')} "
			f"OA={row.get('test_accuracy')} macro_F1={row.get('test_macro_f1')}"
		)


if __name__ == "__main__":
	main()
