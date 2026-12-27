# -*- coding: utf-8 -*-
"""启动 6 个分类任务的训练，复用 F:\\YMH\\yanye_11_23\\3模型训练.py。

只读取主目录的训练脚本和数据；所有结果写入本目录的 results/。
"""

import copy
import sys
import traceback
from pathlib import Path


COMMON_DIR = Path(__file__).resolve().parent.parent / "common"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
import training_module as module  # noqa: E402


TRAINER_PATH = COMMON_DIR / "training_module.py"
OUTPUT_ROOT = Path(__file__).resolve().parent / "results"
TASKS = (
	"颜色类别",
	"成熟度标签",
	"结构标签",
	"身份标签",
	"油分标签",
	"色度标签",
)

CONFIG_OVERRIDES = {
	"data_root": r"F:\YMH\yanye_11_23\data_process",
	"model_path": r"F:\YMH\yanye_11_23\model.py",
	"output_root": str(OUTPUT_ROOT),
	"train_augment": False,
	"epochs": 100,
	"early_stopping_patience": 20,
	"monitor_metric": "val_macro_f1",
	"run_name": "",
	"save_eval_predictions": True,
	"save_plots": True,
	"continue_on_error": True,
}


def main():
	if not TRAINER_PATH.is_file():
		raise FileNotFoundError(TRAINER_PATH)
	# 只影响本进程内导入的模块对象，不修改主目录的训练脚本。
	module.TARGET_COLUMNS = TASKS
	OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

	print("=" * 100)
	print("六任务训练")
	print(f"训练脚本: {TRAINER_PATH}")
	print(f"输出目录: {OUTPUT_ROOT}")
	print(f"任务: {', '.join(TASKS)}")
	print("=" * 100)

	results = []
	for task in TASKS:
		config = copy.deepcopy(module.CONFIG)
		config.update(CONFIG_OVERRIDES)
		try:
			result = module.train_task(task, config)
		except Exception as exc:  # noqa: BLE001
			traceback.print_exc()
			result = {
				"target_column": task,
				"status": "failed",
				"error": str(exc),
				"run_dir": "",
			}
		results.append(result)
		module.append_global_summary(OUTPUT_ROOT, result)
		print(
			f"[完成] {task}: status={result.get('status')}, "
			f"best_epoch={result.get('best_epoch')}, "
			f"test_accuracy={result.get('test_accuracy')}, "
			f"test_macro_f1={result.get('test_macro_f1')}"
		)

	print("\n全部任务结束")
	for result in results:
		print(
			f"  {result.get('target_column')}: {result.get('status')} "
			f"{result.get('run_dir')}"
		)
	print(f"结果根目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
	main()
