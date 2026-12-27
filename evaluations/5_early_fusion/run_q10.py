# -*- coding: utf-8 -*-
"""Q10：在相同划分、相同 seed 下训练 HRFNet 与 Early-Fusion CNN（六任务 × 3 seeds）。

输出：results/<模型名>/<任务>/seed_XX/（含 test_predictions.csv 等）
"""

import copy
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = Path(r"F:\YMH\审稿意见\common")
MODELS_DIR = PROJECT_DIR / "models"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
if str(MODELS_DIR) not in sys.path:
	sys.path.insert(0, str(MODELS_DIR))
import training_module  # noqa: E402

DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
OUTPUT_ROOT = PROJECT_DIR / "results"
HRFNET_MODEL = Path(r"F:\YMH\yanye_11_23\model.py")
EF_MODEL = MODELS_DIR / "early_fusion_cnn.py"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
SEEDS = (42, 43, 44)
MODELS = (
	("HRFNet", HRFNET_MODEL),
	("EarlyFusionCNN", EF_MODEL),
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
	training_module.TARGET_COLUMNS = TASKS
	OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
	for model_name, model_path in MODELS:
		for task in TASKS:
			for seed in SEEDS:
				config = copy.deepcopy(training_module.CONFIG)
				config.update(BASE_CONFIG)
				config["output_root"] = str(OUTPUT_ROOT / model_name)
				config["model_path"] = str(model_path)
				config["run_name"] = f"seed_{seed}"
				config["seed"] = seed
				run_dir = (
					Path(config["output_root"]) / task / config["run_name"]
				)
				if run_dir.exists():
					if (run_dir / "test_metrics.json").is_file():
						print(f"跳过已完成: {run_dir}", flush=True)
						continue
					shutil.rmtree(run_dir)
				print(
					f"\n{'=' * 90}\n{model_name} | {task} | seed={seed}\n"
					f"model={model_path}\n{'=' * 90}",
					flush=True,
				)
				try:
					result = training_module.train_task(task, config)
				except Exception as exc:  # noqa: BLE001
					print(
						f"[失败] {model_name} {task} seed={seed}: {exc}",
						flush=True,
					)
					result = {
						"target_column": task,
						"run_name": f"seed_{seed}",
						"status": "failed",
						"error": str(exc),
						"run_dir": "",
					}
				training_module.append_global_summary(
					Path(config["output_root"]), result
				)
	print(f"\n全部完成: {OUTPUT_ROOT}")


if __name__ == "__main__":
	main()
