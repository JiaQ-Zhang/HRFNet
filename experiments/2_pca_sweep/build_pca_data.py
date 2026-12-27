# -*- coding: utf-8 -*-
"""6_pca实验（六任务版）：为每个分类任务构建 k=20/30/40/50/60 维 PCA 数据集。

每个任务：
	1. 从 data_process/<任务> 读取 split 的 patch 位置/标签/PNG，
	   按样本ID从 H:\\上六片高光谱 重建原始 480 波段 patch。
	2. 用该任务训练集每个 patch 的前景平均光谱（480 维，前景=波段均值>2000）拟合 PCA(60)。
	3. 把三个 split 投影到前 k 个分量（k=20/30/40/50/60），写入 pca_data/<任务>/kXX/<split>/。
	4. 该任务完成后删除其 raw 中间数据，控制磁盘占用。

只读：data_process、样本索引与标签.csv、H:\\上六片高光谱。
输出：pca_data/<任务>/kXX/…
"""

import csv
import os
import shutil
import sys
from pathlib import Path

if os.name == "nt" and sys.prefix != sys.base_prefix:
	dll_dir = Path(sys.prefix) / "Library" / "bin"
	if dll_dir.is_dir():
		os.add_dll_directory(str(dll_dir))

import numpy as np
from sklearn.decomposition import PCA
from spectral import envi

PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
RAW_ROOT = Path(r"H:\上六片高光谱")
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
SPLITS = ("train", "val", "test")
PATCH_SIZE = 16
BANDS = 480
K_VARIANTS = (20, 30, 40, 50, 60)
MAX_K = 60
FOREGROUND_THRESHOLD = 2000.0
MIN_FOREGROUND = 8
CHUNK = 1024
SEED = 42


def read_index():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	return {row["样本ID"]: row for row in rows}


def build_raw(task, raw_dir, index):
	raw_dir.mkdir(parents=True, exist_ok=True)
	src_task = DATA_ROOT / task
	for split in SPLITS:
		src_dir = src_task / split
		sample_ids = np.load(src_dir / "sample_ids.npy")
		patch_xy = np.load(src_dir / "patch_xy.npy")
		count = len(sample_ids)
		out = np.lib.format.open_memmap(
			raw_dir / f"{split}_raw_480.npy", mode="w+",
			dtype=np.uint16, shape=(count, PATCH_SIZE, PATCH_SIZE, BANDS),
		)
		indices_by_sample = {}
		for i, sid in enumerate(sample_ids):
			indices_by_sample.setdefault(str(sid), []).append(i)
		done = 0
		for sid, indices in indices_by_sample.items():
			row = index[sid]
			cube = envi.open(row["HDR路径"]).open_memmap()
			for i in indices:
				x0, y0 = patch_xy[i]
				x0, y0 = int(x0), int(y0)
				out[i] = np.asarray(
					cube[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE, :]
				)
			done += len(indices)
			if done % 5000 < len(indices):
				print(f"  {task} {split}: {done}/{count}", flush=True)
		out.flush()
		del out
		print(f"  {task} {split} raw 完成: {count}", flush=True)


def foreground_mean_spectrum(patch):
	spectra = patch.reshape(-1, BANDS)
	pixel_mean = spectra.mean(axis=1)
	mask = pixel_mean > FOREGROUND_THRESHOLD
	if int(mask.sum()) < MIN_FOREGROUND:
		return spectra.mean(axis=0)
	return spectra[mask].mean(axis=0)


def fit_and_project(task, raw_dir):
	src_task = DATA_ROOT / task
	raw = np.load(raw_dir / "train_raw_480.npy", mmap_mode="r")
	n = raw.shape[0]
	features = np.empty((n, BANDS), dtype=np.float32)
	for start in range(0, n, CHUNK):
		end = min(start + CHUNK, n)
		block = np.asarray(raw[start:end], dtype=np.float32)
		for j in range(end - start):
			features[start + j] = foreground_mean_spectrum(block[j])
	pca = PCA(n_components=MAX_K, random_state=SEED)
	pca.fit(features)
	del raw, features
	print(f"  {task} PCA(60) 拟合完成", flush=True)

	task_root = PROJECT_DIR / "pca_data" / task
	task_root.mkdir(parents=True, exist_ok=True)
	for k in K_VARIANTS:
		task_k = task_root / f"k{k:02d}"
		if task_k.exists():
			shutil.rmtree(task_k)
		task_k.mkdir(parents=True, exist_ok=True)
		np.save(task_k / "class_names.npy", np.load(src_task / "class_names.npy"))
		np.save(
			task_k / "class_leaf_counts.npy",
			np.load(src_task / "class_leaf_counts.npy"),
		)
		np.save(
			task_k / "split_patch_counts.npy",
			np.load(src_task / "split_patch_counts.npy"),
		)
		mean_k = pca.mean_.astype(np.float32)
		comp_k = pca.components_[:k].astype(np.float32)
		for split in SPLITS:
			split_dir = task_k / split
			split_dir.mkdir(parents=True, exist_ok=True)
			src_dir = src_task / split
			for name in (
				"png_patches.npy", "labels.npy", "sample_ids.npy",
				"patch_xy.npy", "patch_index.npy",
			):
				shutil.copy2(src_dir / name, split_dir / name)
			raw = np.load(raw_dir / f"{split}_raw_480.npy", mmap_mode="r")
			m = raw.shape[0]
			out = np.lib.format.open_memmap(
				split_dir / "hdr_pca_patches.npy", mode="w+",
				dtype=np.float32, shape=(m, PATCH_SIZE, PATCH_SIZE, k),
			)
			for start in range(0, m, CHUNK):
				end = min(start + CHUNK, m)
				block = np.asarray(raw[start:end], dtype=np.float32)
				pixels = block.reshape(-1, BANDS)
				projected = (pixels - mean_k) @ comp_k.T
				out[start:end] = projected.reshape(
					end - start, PATCH_SIZE, PATCH_SIZE, k
				)
			out.flush()
			del out, raw
		print(f"  {task} k={K_VARIANTS} 投影完成", flush=True)


def main():
	index = read_index()
	for task in TASKS:
		print(f"\n===== {task} =====", flush=True)
		raw_dir = PROJECT_DIR / "raw_480" / task
		build_raw(task, raw_dir, index)
		fit_and_project(task, raw_dir)
		shutil.rmtree(raw_dir)
		print(f"{task} 完成，raw 已删除", flush=True)
	print(f"\n全部完成: {PROJECT_DIR / 'pca_data'}")


if __name__ == "__main__":
	main()
