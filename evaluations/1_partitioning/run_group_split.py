# -*- coding: utf-8 -*-
"""Q1：在组级划分数据上训练六任务（每任务1次，seed=42）。

组级划分：同(产地编号,等级)的3片叶整组同进一个集合（先运行 build_group_split_data.py）。
输出：results_group_split/<任务>/seed_42/（含 test_predictions.csv 等）
"""

import copy
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = Path(r"F:\YMH\审稿意见\common")
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))
import training_module  # noqa: E402

GROUP_DATA_ROOT = PROJECT_DIR / "group_data"
OUTPUT_ROOT = PROJECT_DIR / "results_group_split"
MODEL_PATH = Path(r"F:\YMH\yanye_11_23\model.py")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")

BASE_CONFIG = {
    "data_root": str(GROUP_DATA_ROOT),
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
        print(f"\n{'=' * 90}\n组级划分训练: {task}\n{'=' * 90}", flush=True)
        result = training_module.train_task(task, config)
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
