# -*- coding: utf-8 -*-
"""叶片级划分数据集构建：378 片叶按 7:1:2（train:val:test）划分，同叶 patch 只进一个集合。

流程（每个任务）：
	1. 该任务标签非空的叶片，按类别分层打乱（seed=42），每类按 7:1:2 切叶片数。
	2. 每片叶的全部 patch（取自原三个 split 数组）归入其所属集合。
	3. PCA：在保留的 30 维子空间内用训练叶片的 patch 平均光谱重拟合基并旋转全部 patch。
	4. 输出 leaf_split_data/<任务>/{train,val,test}/ 与 leaf_split_712.csv。

注意：标签为 (产地,等级) 三元组共享的组平均标签，叶片级划分下同一三元组的另两片叶
可能分属不同集合（标签共享，叶本身不共享）；无标签泄漏的严格口径见 Q1 组级划分。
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
OUTPUT_ROOT = PROJECT_DIR / "leaf_split_data"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
SEED = 42
CHUNK = 4096


def read_index():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	leaf_label = {row["样本ID"]: {t: row[t].strip() for t in TASKS} for row in rows}
	return leaf_label


def leaf_counts_split(n):
	"""每类叶片数按 7:1:2 划分（test=round(0.2n), val=round(0.1n), train=余数）。"""
	if n < 3:
		return {"train": n, "val": 0, "test": 0}
	test_count = max(1, int(round(n * RATIOS["test"])))
	val_count = max(1, int(round(n * RATIOS["val"])))
	train_count = n - test_count - val_count
	return {"train": train_count, "val": val_count, "test": test_count}


def build_task(task, leaf_label):
	src_task = DATA_ROOT / task
	source = {name: {} for name in SPLITS}
	for split in SPLITS:
		src_dir = src_task / split
		sample_ids = np.load(src_dir / "sample_ids.npy")
		source[split]["sample_ids"] = sample_ids
		source[split]["png"] = np.load(src_dir / "png_patches.npy", mmap_mode="r")
		source[split]["hdr"] = np.load(src_dir / "hdr_pca_patches.npy", mmap_mode="r")
		source[split]["patch_xy"] = np.load(src_dir / "patch_xy.npy")
		source[split]["patch_index"] = np.load(src_dir / "patch_index.npy")
		source[split]["labels"] = np.load(src_dir / "labels.npy")
		source[split]["by_sample"] = defaultdict(list)
		for i, sid in enumerate(sample_ids):
			source[split]["by_sample"][str(sid)].append(i)

	# 该任务下标签非空的叶片
	valid_leaves = [
		sid for sid, labels in leaf_label.items() if labels[task]
	]
	classes = sorted({leaf_label[sid][task] for sid in valid_leaves})
	rng = np.random.default_rng(SEED)
	leaf_split = {}
	for class_name in classes:
		class_leaves = [
			sid for sid in valid_leaves if leaf_label[sid][task] == class_name
		]
		rng.shuffle(class_leaves)
		counts = leaf_counts_split(len(class_leaves))
		offset = 0
		for split in SPLITS:
			for sid in class_leaves[offset:offset + counts[split]]:
				leaf_split[sid] = split
			offset += counts[split]

	def collect(split_name):
		entries = []
		for src_split in SPLITS:
			for sid, idx_list in source[src_split]["by_sample"].items():
				if leaf_split.get(sid) == split_name:
					entries.extend((src_split, i) for i in idx_list)
		return entries

	split_entries = {name: collect(name) for name in SPLITS}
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
		entries = split_entries[split]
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

	# PCA 30 维子空间内重拟合（仅训练叶片），旋转全部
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
	return leaf_split


def main():
	leaf_label = read_index()
	rows_out = []
	for task in TASKS:
		print(f"\n===== {task} =====", flush=True)
		leaf_split = build_task(task, leaf_label)
		for sid, split in sorted(leaf_split.items()):
			rows_out.append({"任务": task, "样本ID": sid, "split": split})
	with (PROJECT_DIR / "leaf_split_712.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=("任务", "样本ID", "split"))
		writer.writeheader()
		writer.writerows(rows_out)
	print(f"\n划分明细: {PROJECT_DIR / 'leaf_split_712.csv'}")
	print(f"数据目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
	main()
