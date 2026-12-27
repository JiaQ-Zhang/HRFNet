# -*- coding: utf-8 -*-
"""Q2：留出产地（held-out sites）评估数据集构建。

划分（每个任务）：
	- 测试 = 10 个留出产地的全部 patch（这些产地不参与任何训练）；
	- 其余 38 个产地按产地分组：15%（约6个）作为验证产地，其余为训练产地
	  （同一产地的 patch 只在一个集合，train/val/test 互不共享产地）。
	- PCA：在保留的 30 维子空间内用"训练产地"的 patch 平均光谱重拟合基并旋转
	  全部 patch（30→30 正交旋转，不改变保留信息，避免沿用旧划分拟合的基）。

只读：data_process/<任务>、样本索引与标签.csv
输出：site_cv_data/<任务>/{train,val,test}/
"""

import csv
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")
DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
OUTPUT_ROOT = PROJECT_DIR / "site_cv_data"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
SPLITS = ("train", "val", "test")
HELD_OUT_SITES = ("001", "013", "014", "018", "026", "030", "038", "042", "047", "048")
VAL_SITE_FRACTION = 0.15
SEED = 42
CHUNK = 4096


def read_index():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	site_of_sample = {}
	for row in rows:
		site_of_sample[row["样本ID"]] = row["产地编号"]
	return site_of_sample


def build_task(task, site_of_sample):
	src_task = DATA_ROOT / task
	# 收集每个原 split 的样本与索引
	source = {name: {} for name in SPLITS}
	for split in SPLITS:
		src_dir = src_task / split
		sample_ids = np.load(src_dir / "sample_ids.npy")
		source[split]["sample_ids"] = sample_ids
		source[split]["png"] = np.load(src_dir / "png_patches.npy", mmap_mode="r")
		source[split]["hdr"] = np.load(
			src_dir / "hdr_pca_patches.npy", mmap_mode="r"
		)
		source[split]["patch_xy"] = np.load(src_dir / "patch_xy.npy")
		source[split]["patch_index"] = np.load(src_dir / "patch_index.npy")
		source[split]["labels"] = np.load(src_dir / "labels.npy")
		source[split]["by_sample"] = defaultdict(list)
		for i, sid in enumerate(sample_ids):
			source[split]["by_sample"][str(sid)].append(i)

	# 训练/验证产地划分（按产地，非按叶）
	all_sites = sorted({site for site in site_of_sample.values()})
	train_sites_set = {s for s in all_sites if s not in HELD_OUT_SITES}
	rng = np.random.default_rng(SEED)
	val_sites = sorted(
		rng.choice(
			sorted(train_sites_set),
			size=max(1, round(VAL_SITE_FRACTION * len(train_sites_set))),
			replace=False,
		).tolist()
	)
	val_sites_set = set(val_sites)
	train_sites_set = train_sites_set - val_sites_set

	def site_of(sid):
		return site_of_sample[str(sid)]

	def collect(split_name, site_predicate):
		indices = []
		for src_split in SPLITS:
			for sid, idx_list in source[src_split]["by_sample"].items():
				if site_predicate(site_of(sid)):
					indices.extend((src_split, i) for i in idx_list)
		return indices

	split_indices = {
		"train": collect("train", lambda s: s in train_sites_set),
		"val": collect("val", lambda s: s in val_sites_set),
		"test": collect("test", lambda s: s in HELD_OUT_SITES),
	}

	task_dir = OUTPUT_ROOT / task
	if task_dir.exists():
		shutil.rmtree(task_dir)
	task_dir.mkdir(parents=True, exist_ok=True)
	np.save(task_dir / "class_names.npy", np.load(src_task / "class_names.npy"))
	np.save(
		task_dir / "class_leaf_counts.npy",
		np.load(src_task / "class_leaf_counts.npy"),
	)

	split_patch_counts = np.zeros(
		(3, len(np.load(src_task / "class_names.npy"))), dtype=np.int64
	)
	for split_position, split in enumerate(SPLITS):
		entries = split_indices[split]
		total = len(entries)
		split_dir = task_dir / split
		split_dir.mkdir(parents=True, exist_ok=True)
		png_out = np.lib.format.open_memmap(
			split_dir / "png_patches.npy", mode="w+",
			dtype=np.uint8, shape=(total, 16, 16, 3),
		)
		hdr_out = np.lib.format.open_memmap(
			split_dir / "hdr_pca_patches.npy", mode="w+",
			dtype=np.float32, shape=(total, 16, 16, 30),
		)
		xy_out = np.lib.format.open_memmap(
			split_dir / "patch_xy.npy", mode="w+",
			dtype=np.int32, shape=(total, 2),
		)
		idx_out = np.lib.format.open_memmap(
			split_dir / "patch_index.npy", mode="w+",
			dtype=np.int32, shape=(total,),
		)
		sid_out = np.lib.format.open_memmap(
			split_dir / "sample_ids.npy", mode="w+",
			dtype="<U32", shape=(total,),
		)
		label_out = np.lib.format.open_memmap(
			split_dir / "labels.npy", mode="w+",
			dtype=np.int64, shape=(total,),
		)
		for write_position, (src_split, src_index) in enumerate(entries):
			png_out[write_position] = source[src_split]["png"][src_index]
			hdr_out[write_position] = source[src_split]["hdr"][src_index]
			xy_out[write_position] = source[src_split]["patch_xy"][src_index]
			idx_out[write_position] = source[src_split]["patch_index"][src_index]
			sid_out[write_position] = source[src_split]["sample_ids"][src_index]
			label = int(source[src_split]["labels"][src_index])
			label_out[write_position] = label
			split_patch_counts[split_position, label] += 1
		for array in (png_out, hdr_out, xy_out, idx_out, sid_out, label_out):
			array.flush()
			del array
		print(f"{task} {split}: {total} patches", flush=True)

	np.save(task_dir / "split_patch_counts.npy", split_patch_counts)

	# PCA 30 维子空间内重拟合（仅训练产地 patch 的平均光谱），旋转全部
	train_hdr = np.load(task_dir / "train" / "hdr_pca_patches.npy", mmap_mode="r")
	mean_spectra = (
		np.asarray(train_hdr, dtype=np.float32).reshape(train_hdr.shape[0], -1, 30)
		.mean(axis=1)
	)
	pca = PCA(n_components=30, random_state=SEED)
	pca.fit(mean_spectra)
	del train_hdr, mean_spectra
	for split in SPLITS:
		path = task_dir / split / "hdr_pca_patches.npy"
		hdr = np.load(path, mmap_mode="r+")
		n = hdr.shape[0]
		for start in range(0, n, CHUNK):
			end = min(start + CHUNK, n)
			block = np.asarray(hdr[start:end], dtype=np.float32)
			pixels = block.reshape(-1, 30) - pca.mean_
			pixels = pixels @ pca.components_.T
			hdr[start:end] = pixels.reshape(end - start, 16, 16, 30)
		hdr.flush()
		del hdr
	print(f"{task} PCA旋转完成", flush=True)

	return {
		"train_sites": sorted(train_sites_set),
		"val_sites": sorted(val_sites_set),
		"test_sites": sorted(HELD_OUT_SITES),
	}


def main():
	site_of_sample = read_index()
	rows_out = []
	for task in TASKS:
		print(f"\n===== {task} =====", flush=True)
		info = build_task(task, site_of_sample)
		rows_out.append({
			"任务": task,
			"训练产地": ",".join(info["train_sites"]),
			"验证产地": ",".join(info["val_sites"]),
			"留出产地": ",".join(info["test_sites"]),
		})
	with (PROJECT_DIR / "site_cv_split.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(
			f, fieldnames=("任务", "训练产地", "验证产地", "留出产地")
		)
		writer.writeheader()
		writer.writerows(rows_out)
	print(f"\n划分明细: {PROJECT_DIR / 'site_cv_split.csv'}")
	print(f"数据目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
	main()
