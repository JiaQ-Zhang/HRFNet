# -*- coding: utf-8 -*-
"""Q2：留出产地评估训练（六任务各 1 次，seed=42）。

数据：site_cv_data/<任务>/（先运行 build_site_cv_data.py）
输出：site_cv_results/<任务>/seed_42/
"""

import copy
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = Path(r"F:\YMH\审稿意见\common")
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
import training_module  # noqa: E402

DATA_ROOT = PROJECT_DIR / "site_cv_data"
OUTPUT_ROOT = PROJECT_DIR / "site_cv_results"
MODEL_PATH = Path(r"F:\YMH\yanye_11_23\model.py")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")

BASE_CONFIG = {
	"data_root": str(DATA_ROOT),
	"output_root": str(OUTPUT_ROOT),
	"model_path": str(MODEL_PATH),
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
	for task in TASKS:
		config = copy.deepcopy(training_module.CONFIG)
		config.update(BASE_CONFIG)
		config["run_name"] = "seed_42"
		config["seed"] = 42
		run_dir = OUTPUT_ROOT / task / config["run_name"]
		if run_dir.exists():
			if (run_dir / "test_metrics.json").is_file():
				print(f"跳过已完成: {run_dir}", flush=True)
				continue
			shutil.rmtree(run_dir)
		print(f"\n{'=' * 90}\n留出产地评估: {task}\n{'=' * 90}", flush=True)
		try:
			result = training_module.train_task(task, config)
		except Exception as exc:  # noqa: BLE001
			print(f"[失败] {task}: {exc}", flush=True)
			result = {
				"target_column": task,
				"run_name": "seed_42",
				"status": "failed",
				"error": str(exc),
				"run_dir": "",
			}
		training_module.append_global_summary(OUTPUT_ROOT, result)
		print(
			f"[完成] {task}: {result.get('status')} "
			f"test_accuracy={result.get('test_accuracy')} "
			f"test_macro_f1={result.get('test_macro_f1')}",
			flush=True,
		)
	print(f"\n全部完成: {OUTPUT_ROOT}")


if __name__ == "__main__":
	main()
