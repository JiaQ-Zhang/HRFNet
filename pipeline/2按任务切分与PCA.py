# -*- coding: utf-8 -*-
"""按 6 个分类任务分别切分 PNG/HDR，并对 HDR 做 PCA 降维。

处理流程（每个任务独立执行）：
	步骤 0：读取“样本索引与标签.csv”，校验每个样本的 PNG/HDR 路径。
	步骤 1：按任务类别分配 patch 数。每个类别固定切 20000 片，
	        该类别的叶片均分这 20000 片（不能整除时，前若干片多 1 片）。
	步骤 2：每片叶片用等间距网格生成 16x16 的切分位置；
	        PNG 和 HDR 使用同一个 (x0, y0)，保证每次切出的是一对。
	步骤 3：训练集每个 patch 取“非背景区域”的平均光谱（1x480），
	        所有训练集 patch 的特征光谱组成 n x 480，用 PCA 确定 30 个投影方向。
	        背景判定：patch 内像素 480 波段平均反射率 <= 2000（反射率 0.20）。
	步骤 4：训练/验证/测试的每个 16x16x480 HDR patch 都投影到训练集的 PCA 空间，
	        得到 16x16x30；PNG patch 不做 PCA，保持 16x16x3 uint8。
	步骤 5：所有数组保存为 npy，目录为 data_process/<任务>/<split>/。

划分说明：
	- 每片叶片的 n 个 patch 先打乱，再按 7:2:1 划分到 train/val/test；
	  同一片叶片的不同 patch 会分别进入三个 split，每个 patch 只属于一个 split。
	- 每类 20000 片是“整类”总数，因此每类 train 约 14000、val 约 4000、test 约 2000。
	- 验证集和测试集只使用训练集拟合出的 PCA 均值和投影方向，不重新拟合。

文件说明：
	data_process/颜色类别/
	train/  val/  test/
		png_patches.npy        (N,16,16,3)  uint8   # PNG 小块，不做 PCA
		hdr_pca_patches.npy    (N,16,16,30) float32 # HDR 小块经 PCA 降维
		labels.npy             (N,) int64           # 类别索引，对应 class_names.npy
		sample_ids.npy         (N,)                 # 每片 patch 来自哪个叶片
		patch_xy.npy           (N,2)                # 该 patch 左上角 x0,y0
		patch_index.npy        (N,)                 # 该叶片内的第几个 patch
		class_counts.npy       (C,)                 # 本 split 各类别数量
	class_names.npy          (C,)                  # 类别名称（排序后）
	class_leaf_counts.npy    (C,)                  # 各类别叶片数
	class_patch_counts.npy   (C,)                  # 各类别总 patch 数（均为 20000）
	split_patch_counts.npy   (3,C)                 # train/val/test × 类别
	leaf_split.npy                                 # 每片叶片的 split 与 patch 数
	pca_mean.npy             (480,)
	pca_components.npy       (30,480)
	pca_explained_variance_ratio.npy (30,)
	pca_feature_count.npy                          # 拟合 PCA 的训练特征光谱数
	config.npy                                     # 参数配置

结果说明：
| 任务 | 类别（叶片数） | 每类 patch | 总 patch | train | val | test |
| --- | --- | --- | --- | --- | --- | --- |
| 颜色类别 | 微带青141、柠檬黄204、橘黄30 | 20000 | 60000 | 42060 | 11992 | 5948 |
| 成熟度标签 | 假熟120、完熟204、尚熟24、成熟30 | 20000 | 80000 | 56188 | 16185 | 7627 |
| 结构标签 | 尚疏松225、疏松9、稍密135、紧密9 | 20000 | 80000 | 54548 | 16887 | 8565 |
| 身份标签 | 稍厚75、稍薄219、薄84 | 20000 | 60000 | 41884 | 12066 | 6050 |
| 油分标签 | 少42、有231、稍有102 | 20000 | 60000 | 42426 | 11716 | 5858 |
| 色度标签 | 中15、弱138、强207、浓18 | 20000 | 80000 | 54585 | 16469 | 8946 |
"""

import argparse
import csv
import math
import os
import random
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings(
	"ignore",
	message="Parameters with non-lowercase names encountered.*",
)

# spectral 在 Windows conda 环境下需要显式加入 DLL 目录。
_DLL_DIRECTORY_HANDLES = []
if os.name == "nt" and sys.prefix != sys.base_prefix:
	conda_dll_dir = Path(sys.prefix) / "Library" / "bin"
	if conda_dll_dir.is_dir():
		_DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(conda_dll_dir)))

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from spectral import envi
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = PROJECT_DIR / "样本索引与标签.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "data_process"

PATCH_SIZE = 16
BANDS = 480
PCA_COMPONENTS = 30
PATCHES_PER_CLASS = 20000
BACKGROUND_MEAN_THRESHOLD = 2000.0  # HDR 值为反射率 x 10000，2000 即 0.20
MIN_FOREGROUND_PIXELS = 8
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
SPLIT_NAMES = ("train", "val", "test")
SPLIT_SEED = 42
SAMPLE_ID_DTYPE = "<U32"
CLASS_NAME_DTYPE = "<U32"
PROGRESS_BAR_FORMAT = (
	"{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
	"[{elapsed}<{remaining}, {rate_fmt}]"
)

TASK_ALIASES = {
	"color": "颜色类别",
	"maturity": "成熟度标签",
	"structure": "结构标签",
	"identity": "身份标签",
	"oil": "油分标签",
	"chroma": "色度标签",
}
ALL_TASKS = tuple(TASK_ALIASES.values())


def read_index():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as index_file:
		reader = csv.DictReader(index_file)
		rows = list(reader)
		columns = reader.fieldnames or []

	required = {"样本ID", "PNG路径", "HDR路径", *ALL_TASKS}
	missing = sorted(required.difference(columns))
	if missing:
		raise ValueError(f"索引标签表缺少字段: {', '.join(missing)}")
	if not rows:
		raise ValueError(f"索引标签表为空: {INDEX_PATH}")

	for row in rows:
		for column in ("PNG路径", "HDR路径"):
			if not Path(row[column]).is_file():
				raise FileNotFoundError(f"样本 {row['样本ID']} 缺少文件: {row[column]}")
	return rows


def split_patch_counts_for_leaf(patch_count):
	"""一片叶片的 patch_count 个 patch 按 7:2:1 划分到三个 split。"""
	if patch_count <= 0:
		return {"train": 0, "val": 0, "test": 0}
	if patch_count < 3:
		return {"train": patch_count, "val": 0, "test": 0}

	train_count = int(patch_count * SPLIT_RATIOS["train"] + 0.5)
	val_count = int(patch_count * SPLIT_RATIOS["val"] + 0.5)
	test_count = patch_count - train_count - val_count
	# 保证验证集和测试集至少各有 1 片（正常 20000 片/类时不会触发）。
	while test_count < 1:
		test_count += 1
		if val_count > 1:
			val_count -= 1
		else:
			train_count -= 1
	return {"train": train_count, "val": val_count, "test": test_count}


def distribute_patch_counts(total, leaf_count):
	"""把 total 片 patch 尽量均匀地分给 leaf_count 片叶片，总和严格等于 total。"""
	base, remainder = divmod(total, leaf_count)
	return [base + (1 if index < remainder else 0) for index in range(leaf_count)]


def equal_interval_positions(height, width, count):
	"""在图像内生成 count 个等间距的 16x16 patch 左上角坐标。

	行数固定后，每行的 patch 数尽量相等，横向按行内数量等间距排布；
	纵向按行数等间距排布。所有坐标都会裁剪到图像范围内。
	"""
	if count <= 0:
		return []
	if height < PATCH_SIZE or width < PATCH_SIZE:
		raise ValueError(f"图像尺寸 {width}x{height} 小于 patch 尺寸 {PATCH_SIZE}")

	aspect = width / height
	cols = max(1, int(round(math.sqrt(count * aspect))))
	rows = max(1, int(math.ceil(count / cols)))
	while rows * cols < count:
		cols += 1
		rows = max(1, int(math.ceil(count / cols)))

	base, remainder = divmod(count, rows)
	positions = []
	for row_index in range(rows):
		row_count = base + (1 if row_index < remainder else 0)
		if row_count == 0:
			continue
		center_y = (row_index + 0.5) * height / rows
		y0 = int(round(center_y - PATCH_SIZE / 2))
		y0 = min(max(y0, 0), height - PATCH_SIZE)
		for col_index in range(row_count):
			center_x = (col_index + 0.5) * width / row_count
			x0 = int(round(center_x - PATCH_SIZE / 2))
			x0 = min(max(x0, 0), width - PATCH_SIZE)
			positions.append((x0, y0))

	if len(positions) != count:
		raise AssertionError(f"等间距切分生成了 {len(positions)} 个位置，预期 {count} 个")
	return positions


def open_hdr_cube(hdr_path, expected_shape):
	image = envi.open(str(hdr_path))
	if image.shape[2] != BANDS:
		raise ValueError(f"HDR 波段数应为 {BANDS}，实际为 {image.shape[2]}: {hdr_path}")
	if image.shape[:2] != expected_shape:
		raise ValueError(
			f"HDR 空间尺寸 {image.shape[:2]} 与 PNG {expected_shape} 不一致: {hdr_path}"
		)
	cube = image.open_memmap()
	if cube.shape != (expected_shape[0], expected_shape[1], BANDS):
		raise ValueError(f"HDR 内存映射尺寸异常 {cube.shape}: {hdr_path}")
	return cube


def load_png(png_path, expected_shape):
	with Image.open(png_path) as image:
		rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
	if rgb.shape[:2] != expected_shape:
		raise ValueError(
			f"PNG 空间尺寸 {rgb.shape[:2]} 与 HDR {expected_shape} 不一致: {png_path}"
		)
	return rgb


def foreground_mean_spectrum(patch):
	"""取 patch 内非背景像素的平均光谱（1x480）。"""
	spectra = patch.reshape(-1, BANDS)
	pixel_mean = spectra.mean(axis=1)
	mask = pixel_mean > BACKGROUND_MEAN_THRESHOLD
	if int(mask.sum()) < MIN_FOREGROUND_PIXELS:
		return spectra.mean(axis=0), False
	return spectra[mask].mean(axis=0), True


def project_patch(patch, pca_mean, pca_components):
	"""把一个 16x16x480 的 patch 投影到 PCA 空间，返回 16x16x30。"""
	spectra = patch.reshape(-1, BANDS)
	reduced = (spectra - pca_mean) @ pca_components.T
	return reduced.reshape(PATCH_SIZE, PATCH_SIZE, PCA_COMPONENTS)


def build_task_plan(task, rows, patches_per_class):
	"""按类别分配每片叶片的 patch 数，并把每片叶片的 patch 按 7:2:1 分到三个 split。"""
	classes = sorted({row[task].strip() for row in rows if row[task].strip()})
	if len(classes) < 2:
		raise ValueError(f"任务 {task} 的有效类别不足 2 类: {classes}")

	jobs_by_split = {name: [] for name in SPLIT_NAMES}
	leaf_records = []
	class_leaf_counts = []
	class_patch_counts = Counter()
	split_patch_counts = {name: Counter() for name in SPLIT_NAMES}

	for class_index, class_name in enumerate(classes):
		class_rows = [row for row in rows if row[task].strip() == class_name]
		class_leaf_counts.append(len(class_rows))
		patch_counts = distribute_patch_counts(patches_per_class, len(class_rows))

		for leaf_index, row in enumerate(class_rows):
			total_count = patch_counts[leaf_index]
			height, width = _png_spatial_shape(row["PNG路径"])
			positions = equal_interval_positions(height, width, total_count)
			indexed_positions = [
				(patch_index, x0, y0)
				for patch_index, (x0, y0) in enumerate(positions)
			]
			# 每片叶片独立打乱，使 train/val/test 不偏向图像的某一块区域。
			random.Random(
				f"{SPLIT_SEED}:{task}:{row['样本ID']}"
			).shuffle(indexed_positions)

			split_counts = split_patch_counts_for_leaf(total_count)
			train_positions = indexed_positions[: split_counts["train"]]
			val_start = len(train_positions)
			val_positions = indexed_positions[
				val_start: val_start + split_counts["val"]
			]
			test_positions = indexed_positions[
				val_start + split_counts["val"]:
			]
			split_positions_by_name = {
				"train": train_positions,
				"val": val_positions,
				"test": test_positions,
			}

			# 关键：这里是“按 patch 划分”，不是按叶片划分。
			# 同一片叶片的 n 个 patch 被切成互不相交的三段，三段合起来正好覆盖 n 个 patch。
			split_indices = {
				name: [item[0] for item in split_positions]
				for name, split_positions in split_positions_by_name.items()
			}
			if (
				set(split_indices["train"]) & set(split_indices["val"])
				or set(split_indices["train"]) & set(split_indices["test"])
				or set(split_indices["val"]) & set(split_indices["test"])
			):
				raise AssertionError(f"{row['样本ID']} 的 train/val/test 存在交集")
			if sorted(
				split_indices["train"] + split_indices["val"] + split_indices["test"]
			) != list(range(total_count)):
				raise AssertionError(f"{row['样本ID']} 的 patch 划分不完整")

			leaf_record = {
				"sample_id": row["样本ID"],
				"label": class_name,
				"total_patch_count": total_count,
				"train_patch_count": 0,
				"val_patch_count": 0,
				"test_patch_count": 0,
			}
			for split_name in SPLIT_NAMES:
				split_positions = split_positions_by_name[split_name]
				leaf_record[f"{split_name}_patch_count"] = len(split_positions)
				if not split_positions:
					continue
				jobs_by_split[split_name].append({
					"row": row,
					"class_index": class_index,
					"spatial_shape": (height, width),
					"positions": split_positions,
				})
				split_patch_counts[split_name][class_name] += len(split_positions)

			class_patch_counts[class_name] += total_count
			leaf_records.append(leaf_record)

	for split_name in SPLIT_NAMES:
		for class_name in classes:
			if split_patch_counts[split_name][class_name] == 0:
				raise ValueError(
					f"任务 {task} 的 {split_name} 集没有类别 {class_name} 的 patch"
				)

	# 每类总数必须严格等于 patches_per_class。
	for class_name in classes:
		if class_patch_counts[class_name] != patches_per_class:
			raise AssertionError(
				f"任务 {task} 类别 {class_name} 切了 "
				f"{class_patch_counts[class_name]} 片，预期 {patches_per_class} 片"
			)

	return {
		"classes": classes,
		"class_leaf_counts": class_leaf_counts,
		"class_patch_counts": dict(class_patch_counts),
		"split_patch_counts": split_patch_counts,
		"jobs_by_split": jobs_by_split,
		"leaf_records": leaf_records,
	}


def save_pca(task_dir, pca, feature_count):
	np.save(task_dir / "pca_mean.npy", pca.mean_.astype(np.float32), allow_pickle=False)
	np.save(
		task_dir / "pca_components.npy",
		pca.components_.astype(np.float32),
		allow_pickle=False,
	)
	np.save(
		task_dir / "pca_explained_variance_ratio.npy",
		pca.explained_variance_ratio_.astype(np.float32),
		allow_pickle=False,
	)
	np.save(
		task_dir / "pca_feature_count.npy",
		np.asarray(feature_count, dtype=np.int64),
		allow_pickle=False,
	)


def save_split_arrays(split_dir, split_data, class_count):
	split_dir.mkdir(parents=True, exist_ok=True)
	np.save(split_dir / "png_patches.npy", split_data["png"], allow_pickle=False)
	np.save(split_dir / "hdr_pca_patches.npy", split_data["hdr"], allow_pickle=False)
	np.save(split_dir / "labels.npy", split_data["labels"], allow_pickle=False)
	np.save(split_dir / "sample_ids.npy", split_data["sample_ids"], allow_pickle=False)
	np.save(split_dir / "patch_xy.npy", split_data["patch_xy"], allow_pickle=False)
	np.save(split_dir / "patch_index.npy", split_data["patch_index"], allow_pickle=False)
	class_counts = np.bincount(
		split_data["labels"], minlength=class_count
	).astype(np.int64)
	np.save(split_dir / "class_counts.npy", class_counts, allow_pickle=False)


def process_task(task, rows, output_root, overwrite, patches_per_class):
	task_dir = output_root / task
	required_outputs = [
		task_dir / "pca_components.npy",
		task_dir / "class_names.npy",
		task_dir / "leaf_split.npy",
	]
	for split_name in SPLIT_NAMES:
		required_outputs.extend(
			task_dir / split_name / name
			for name in (
				"png_patches.npy",
				"hdr_pca_patches.npy",
				"labels.npy",
				"sample_ids.npy",
			)
		)
	if all(path.is_file() for path in required_outputs) and not overwrite:
		print(f"跳过已完成任务: {task}（使用 --overwrite 可重新生成）")
		return
	if task_dir.exists():
		shutil.rmtree(task_dir)
	task_dir.mkdir(parents=True, exist_ok=True)

	print(f"\n{'=' * 80}\n任务: {task}")
	plan = build_task_plan(task, rows, patches_per_class)
	classes = plan["classes"]
	print(
		"类别叶片数: "
		+ ", ".join(
			f"{name}={count}"
			for name, count in zip(classes, plan["class_leaf_counts"])
		)
	)
	print(
		"每类 patch 总数: "
		+ ", ".join(f"{name}={count}" for name, count in plan["class_patch_counts"].items())
	)
	for split_name in SPLIT_NAMES:
		print(
			f"  {split_name}: "
			+ ", ".join(
				f"{name}={plan['split_patch_counts'][split_name][name]}"
				for name in classes
			)
		)

	# ---------- 步骤 3：训练集特征光谱与 PCA ----------
	train_jobs = plan["jobs_by_split"]["train"]
	train_total = sum(len(job["positions"]) for job in train_jobs)
	feature_spectra = np.empty((train_total, BANDS), dtype=np.float32)
	feature_position = 0
	background_fallbacks = 0

	for job in tqdm(
		train_jobs,
		desc=f"{task} 步骤3/5 训练集特征光谱",
		unit="叶片",
		bar_format=PROGRESS_BAR_FORMAT,
		mininterval=1,
		disable=None,
	):
		row = job["row"]
		cube = open_hdr_cube(Path(row["HDR路径"]), job["spatial_shape"])
		for _, x0, y0 in job["positions"]:
			patch = np.ascontiguousarray(
				cube[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE, :], dtype=np.float32
			)
			feature, is_foreground = foreground_mean_spectrum(patch)
			feature_spectra[feature_position] = feature
			feature_position += 1
			if not is_foreground:
				background_fallbacks += 1

	if feature_position != train_total:
		raise AssertionError(f"训练集特征光谱数 {feature_position} != {train_total}")
	print(f"训练集特征光谱: {train_total} 条; 全背景 patch: {background_fallbacks}")

	pca = PCA(
		n_components=min(PCA_COMPONENTS, train_total, BANDS),
		svd_solver="auto",
		random_state=SPLIT_SEED,
	)
	pca.fit(feature_spectra)
	print(
		f"PCA: {pca.components_.shape[0]} 维; "
		f"累计解释方差={float(pca.explained_variance_ratio_.sum()):.4f}"
	)
	save_pca(task_dir, pca, train_total)
	del feature_spectra

	pca_mean = pca.mean_.astype(np.float32)
	pca_components = pca.components_.astype(np.float32)

	# ---------- 步骤 4/5：投影各 split 并保存 npy ----------
	for split_name in SPLIT_NAMES:
		jobs = plan["jobs_by_split"][split_name]
		split_total = sum(len(job["positions"]) for job in jobs)
		max_id_length = max(len(job["row"]["样本ID"]) for job in jobs)

		split_data = {
			"png": np.empty((split_total, PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8),
			"hdr": np.empty(
				(split_total, PATCH_SIZE, PATCH_SIZE, PCA_COMPONENTS), dtype=np.float32
			),
			"labels": np.empty(split_total, dtype=np.int64),
			"sample_ids": np.empty(split_total, dtype=f"<U{max_id_length + 1}"),
			"patch_xy": np.empty((split_total, 2), dtype=np.int32),
			"patch_index": np.empty(split_total, dtype=np.int32),
		}
		write_position = 0
		for job in tqdm(
			jobs,
			desc=f"{task} {split_name} 投影",
			unit="叶片",
			bar_format=PROGRESS_BAR_FORMAT,
			mininterval=1,
			disable=None,
		):
			row = job["row"]
			spatial_shape = job["spatial_shape"]
			rgb = load_png(row["PNG路径"], spatial_shape)
			cube = open_hdr_cube(Path(row["HDR路径"]), spatial_shape)
			for patch_index, x0, y0 in job["positions"]:
				png_patch = np.ascontiguousarray(
					rgb[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE, :]
				)
				hdr_patch = np.ascontiguousarray(
					cube[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE, :], dtype=np.float32
				)
				split_data["png"][write_position] = png_patch
				split_data["hdr"][write_position] = project_patch(
					hdr_patch, pca_mean, pca_components
				)
				split_data["labels"][write_position] = job["class_index"]
				split_data["sample_ids"][write_position] = row["样本ID"]
				split_data["patch_xy"][write_position] = (x0, y0)
				split_data["patch_index"][write_position] = patch_index
				write_position += 1

		if write_position != split_total:
			raise AssertionError(f"{split_name} 写入 {write_position} 片 != {split_total}")
		save_split_arrays(task_dir / split_name, split_data, len(classes))
		print(f"{split_name}: 保存 {split_total} 片 patch")
		del split_data

	# ---------- 保存任务级元数据 ----------
	np.save(task_dir / "class_names.npy", np.asarray(classes, dtype=CLASS_NAME_DTYPE))
	np.save(
		task_dir / "class_leaf_counts.npy",
		np.asarray(plan["class_leaf_counts"], dtype=np.int64),
	)
	np.save(
		task_dir / "class_patch_counts.npy",
		np.asarray(
			[plan["class_patch_counts"][name] for name in classes], dtype=np.int64
		),
	)
	split_patch_matrix = np.asarray(
		[
			[plan["split_patch_counts"][split_name][name] for name in classes]
			for split_name in SPLIT_NAMES
		],
		dtype=np.int64,
	)
	np.save(task_dir / "split_patch_counts.npy", split_patch_matrix)
	np.save(task_dir / "split_names.npy", np.asarray(SPLIT_NAMES, dtype="<U8"))

	leaf_dtype = np.dtype([
		("sample_id", SAMPLE_ID_DTYPE),
		("label", CLASS_NAME_DTYPE),
		("total_patch_count", "<i4"),
		("train_patch_count", "<i4"),
		("val_patch_count", "<i4"),
		("test_patch_count", "<i4"),
	])
	leaf_array = np.asarray(
		[
			(
				record["sample_id"],
				record["label"],
				record["total_patch_count"],
				record["train_patch_count"],
				record["val_patch_count"],
				record["test_patch_count"],
			)
			for record in plan["leaf_records"]
		],
		dtype=leaf_dtype,
	)
	np.save(task_dir / "leaf_split.npy", leaf_array)

	config_dtype = np.dtype([
		("task", "<U32"),
		("patch_size", "<i4"),
		("bands", "<i4"),
		("pca_components", "<i4"),
		("patches_per_class", "<i4"),
		("background_mean_threshold", "<f4"),
		("split_train", "<f4"),
		("split_val", "<f4"),
		("split_test", "<f4"),
		("split_seed", "<i4"),
		("split_unit", "<U32"),
		("pca_fit_unit", "<U128"),
	])
	config = np.asarray(
		(
			task,
			PATCH_SIZE,
			BANDS,
			PCA_COMPONENTS,
			patches_per_class,
			BACKGROUND_MEAN_THRESHOLD,
			SPLIT_RATIOS["train"],
			SPLIT_RATIOS["val"],
			SPLIT_RATIOS["test"],
			SPLIT_SEED,
			"patch",
			"mean foreground spectrum of each training patch",
		),
		dtype=config_dtype,
	)
	np.save(task_dir / "config.npy", config)

	print(f"任务 {task} 完成: {task_dir}")


def _png_spatial_shape(png_path):
	with Image.open(png_path) as image:
		width, height = image.size
	return height, width


def parse_arguments():
	parser = argparse.ArgumentParser(
		description="按 6 个分类任务切分 PNG/HDR，并用训练集特征光谱做 PCA"
	)
	parser.add_argument(
		"--tasks",
		nargs="+",
		default=["all"],
		choices=["all", *TASK_ALIASES.keys()],
		help="要处理的任务；默认 all",
	)
	parser.add_argument(
		"--output-root",
		type=Path,
		default=DEFAULT_OUTPUT_ROOT,
		help="输出根目录，默认 F:\\YMH\\yanye_11_23\\data_process",
	)
	parser.add_argument(
		"--overwrite",
		action="store_true",
		help="覆盖已存在的任务目录",
	)
	parser.add_argument(
		"--patches-per-class",
		type=int,
		default=PATCHES_PER_CLASS,
		help="每个类别切多少片 patch，默认 20000（调小可用于快速测试）",
	)
	return parser.parse_args()


def main():
	args = parse_arguments()
	rows = read_index()
	output_root = args.output_root.resolve()
	output_root.mkdir(parents=True, exist_ok=True)

	if "all" in args.tasks:
		tasks = list(ALL_TASKS)
	else:
		tasks = [TASK_ALIASES[name] for name in args.tasks]

	np.save(output_root / "tasks.npy", np.asarray(tasks, dtype="<U32"))
	print(f"索引样本数: {len(rows)}")
	print(f"输出目录: {output_root}")
	print(f"待处理任务: {', '.join(tasks)}")

	for task in tasks:
		process_task(
			task,
			rows,
			output_root,
			args.overwrite,
			args.patches_per_class,
		)

	print(f"\n全部完成: {output_root}")


if __name__ == "__main__":
	main()
