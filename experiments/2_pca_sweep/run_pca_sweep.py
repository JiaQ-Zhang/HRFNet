# -*- coding: utf-8 -*-
"""6_pca实验（六任务版）：每个任务 × k=20/30/40/50/60 各训练 1 次（seed=42）。

数据：pca_data/<任务>/kXX/（先运行 build_pca_data.py）
输出：results/<任务>/kXX/seed_42/
"""

import copy
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
	sys.path.insert(0, str(PROJECT_DIR))
import pca_training_module as training_module  # noqa: E402

DATA_ROOT = PROJECT_DIR / "pca_data"
OUTPUT_ROOT = PROJECT_DIR / "results"
MODEL_PATH = Path(r"F:\YMH\yanye_11_23\model.py")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
K_VARIANTS = (20, 30, 40, 50, 60)
SEED = 42

BASE_CONFIG = {
	"model_path": str(MODEL_PATH),
	"train_augment": False,
	"epochs": 100,
	"early_stopping_patience": 20,
	"monitor_metric": "val_macro_f1",
	"batch_size": 512,
	"eval_batch_size": 2048,
	"num_workers": 8,
	"image_size": 16,
	"save_eval_predictions": True,
	"save_plots": True,
	"overwrite_run": False,
}


def main():
	training_module.TARGET_COLUMNS = TASKS
	OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
	for task in TASKS:
		for k in K_VARIANTS:
			task_label = f"k{k:02d}"
			config = copy.deepcopy(training_module.CONFIG)
			config.update(BASE_CONFIG)
			config["data_root"] = str(DATA_ROOT / task)
			config["output_root"] = str(OUTPUT_ROOT / task)
			config["hdr_channels"] = k
			config["run_name"] = f"seed_{SEED}"
			config["seed"] = SEED
			run_dir = (
				Path(config["output_root"]) / task_label / config["run_name"]
			)
			if run_dir.exists():
				if (run_dir / "test_metrics.json").is_file():
					print(f"跳过已完成: {run_dir}", flush=True)
					continue
				shutil.rmtree(run_dir)
			print(
				f"\n{'=' * 90}\n{task} | PCA k={k} | seed={SEED}\n{'=' * 90}",
				flush=True,
			)
			try:
				result = training_module.train_task(task_label, config)
			except Exception as exc:  # noqa: BLE001
				print(f"[失败] {task} k={k}: {exc}", flush=True)
				result = {
					"target_column": task_label,
					"run_name": f"seed_{SEED}",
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
