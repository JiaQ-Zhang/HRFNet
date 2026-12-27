# -*- coding: utf-8 -*-
"""6_pca实验（六任务版）：单样本推理时间测量（每任务 × 每 k）。"""
import csv
import importlib.util
import sys
import time
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
MODEL_PATH = Path(r"F:\YMH\yanye_11_23\model.py")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
K_VARIANTS = (20, 30, 40, 50, 60)
WARMUP = 20
REPEATS = 200


def load_model_class():
	spec = importlib.util.spec_from_file_location(
		"tobacco_dual_input_model", MODEL_PATH
	)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module.DualInputModel


def main():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	DualInputModel = load_model_class()
	print(f"device={device}")
	rows_out = []
	for task in TASKS:
		for k in K_VARIANTS:
			checkpoint_path = (
				RESULTS_ROOT / task / f"k{k:02d}" / "seed_42" / "best_model.pt"
			)
			if not checkpoint_path.is_file():
				print(f"{task} k={k}: 缺少 best_model.pt，跳过")
				continue
			checkpoint = torch.load(
				checkpoint_path, map_location=device, weights_only=False
			)
			model = DualInputModel(
				num_classes=len(checkpoint["class_names"]), npy_in_channels=k
			).to(device)
			model.load_state_dict(checkpoint["model_state_dict"])
			model.eval()
			hdr = torch.randn(1, k, 16, 16, device=device)
			png = torch.randn(1, 3, 16, 16, device=device)
			with torch.inference_mode():
				for _ in range(WARMUP):
					model(hdr, png)
				torch.cuda.synchronize() if device.type == "cuda" else None
				start = time.perf_counter()
				for _ in range(REPEATS):
					model(hdr, png)
				torch.cuda.synchronize() if device.type == "cuda" else None
				elapsed = time.perf_counter() - start
			ms = elapsed / REPEATS * 1000
			rows_out.append({"任务": task, "k": k, "推理时间_ms": round(ms, 3)})
			print(f"{task} k={k}: {ms:.2f} ms/sample", flush=True)
	with (PROJECT_DIR / "推理时间_六任务.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=("任务", "k", "推理时间_ms"))
		writer.writeheader()
		writer.writerows(rows_out)
	print(f"已写入: {PROJECT_DIR / '推理时间_六任务.csv'}")


if __name__ == "__main__":
	main()
