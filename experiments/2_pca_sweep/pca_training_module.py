# -*- coding: utf-8 -*-
"""在 data_process 数据集上训练 HRFNet（DualInputModel），支持单任务或多任务。

使用方式：
	1. 修改下面的 TARGET_COLUMNS 元组，选择要训练的任务。
	   例如只训练油分：TARGET_COLUMNS = ("油分标签",)
	   例如训练两个：  TARGET_COLUMNS = ("油分标签", "颜色类别")
	2. 按需修改 CONFIG 中的训练参数。
	3. 运行：python 3模型训练.py

重要说明：
	- model.py 只读取、不修改；脚本通过 importlib 动态加载它。
	- 每个任务独立训练、独立保存日志/配置/模型/指标。
	- 训练产物保存在 train/<任务名>/<run_name>/ 下，run_name 默认为时间戳。
	- 本脚本不会自动删除已有 run 目录；只有 overwrite_run=True 时才会删除同名 run。

每个 run 目录会保存：
	config.json                 本次训练的全部参数与解析结果
	environment.json            Python/PyTorch/CUDA/GPU/model.py 哈希等环境信息
	dataset_info.json           各 split 数量、类别分布、形状、数据来源
	model_summary.txt           模型结构与参数量
	training.log                训练日志（含每个 epoch、每个 batch 的进度、最优模型更新）
	history.csv                 每个 epoch 的 loss/accuracy/macro-F1 等指标
	batch_history.csv           按间隔记录的 batch 级 loss/accuracy/lr
	best_model.pt               验证集监控指标最优的模型（含优化器/调度器/类别映射等）
	last_model.pt               最后一个 epoch 的模型（可选）
	val_metrics.json            最优模型在验证集上的完整指标
	test_metrics.json           最优模型在测试集上的完整指标
	test_per_class.csv          测试集各类别 precision/recall/F1/support
	test_confusion_matrix.csv   测试集混淆矩阵
	val_predictions.csv         验证集逐 patch 预测结果与概率
	test_predictions.csv        测试集逐 patch 预测结果与概率
	plots/                      loss/accuracy/macro-F1 曲线与混淆矩阵图（可选）
	run_summary.json            本次 run 的汇总（状态、最优 epoch、指标、文件路径）
	errors.log（位于 train/ 根目录）  失败任务的完整 traceback
	train/summary.csv           所有任务/所有 run 的汇总表
	train/summary.json          所有任务/所有 run 的汇总 JSON
"""

import copy
import csv
import functools
import hashlib
import importlib.util
import json
import logging
import os
import platform
import random
import shutil
import sys
import time
import traceback
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# 一、训练配置区（按需修改）
# ============================================================================

PROJECT_DIR = Path(__file__).resolve().parent

# 要训练的任务，可写一个或多个；必须是 data_process 下的目录名。
TARGET_COLUMNS = (
	"油分标签",
	"颜色类别",
	"成熟度标签",
	"结构标签",
	"身份标签",
	"色度标签",
)

ALL_TASKS = (
	"颜色类别",
	"成熟度标签",
	"结构标签",
	"身份标签",
	"油分标签",
	"色度标签",
)

CONFIG = {
	# ---------------- 路径 ----------------
	"data_root": str(PROJECT_DIR / "data_process"),
	"output_root": str(PROJECT_DIR / "train"),
	"model_path": str(PROJECT_DIR / "model.py"),
	"run_name": "",  # 空字符串 = 自动使用时间戳，避免覆盖旧 run

	# ---------------- 数据 ----------------
	"image_size": 16,          # model.py 固定按 16x16 设计
	"hdr_channels": 30,        # HDR PCA 通道数
	"num_classes": 0,          # 0 = 从 class_names.npy 自动读取
	"num_workers": 8,
	"pin_memory": True,
	"persistent_workers": True,
	"prefetch_factor": 2,
	"array_cache_size": 4,     # 每个 worker 缓存的 memmap 数组数
	"max_train_samples": 0,    # 0 = 使用全部；调试时可设小值
	"max_val_samples": 0,
	"max_test_samples": 0,

	# ---------------- 输入归一化 ----------------
	# per_patch_minmax：每个 patch 自身 min-max 到 0~1（沿用旧流程）
	# global_standard：用训练集逐通道均值/标准差标准化
	# none：不处理
	"hdr_normalize": "global_standard",
	"png_scale": True,         # True = PNG / 255.0

	# ---------------- 训练 ----------------
	"epochs": 100,
	"batch_size": 512,
	"eval_batch_size": 2048,
	"train_drop_last": True,   # 建议 True：避免最后 1 个样本触发 BatchNorm 报错
	"grad_accum_steps": 1,
	"learning_rate": 1e-3,
	"weight_decay": 1e-4,
	"optimizer": "adamw",      # adamw / adam / sgd
	"betas": (0.9, 0.999),
	"eps": 1e-8,
	"momentum": 0.9,           # SGD
	"nesterov": False,         # SGD
	"scheduler": "cosine",     # cosine / step / plateau / none
	"min_lr": 1e-6,
	"warmup_epochs": 0,
	"warmup_start_factor": 0.1,
	"step_size": 30,
	"step_gamma": 0.1,
	"plateau_factor": 0.5,
	"plateau_patience": 5,
	"label_smoothing": 0.0,
	"class_weights": "none",   # none / inverse_frequency
	"grad_clip_norm": 1.0,     # 0 = 不裁剪
	"amp": "bf16",             # bf16 / fp16 / none
	"device": "auto",          # auto / cuda / cpu
	"seed": 42,
	"deterministic": False,
	"num_threads": 0,          # 0 = PyTorch 默认
	"cudnn_benchmark": True,
	"tf32": True,

	# ---------------- 模型选择 / 早停 ----------------
	"monitor_metric": "val_macro_f1",  # val_macro_f1 / val_accuracy / val_loss
	"early_stopping_patience": 20,     # 0 = 关闭早停
	"save_last_model": True,

	# ---------------- 数据增强（仅训练集） ----------------
	"train_augment": False,
	"horizontal_flip_prob": 0.50,
	"vertical_flip_prob": 0.50,
	"rotate_90_prob": 0.75,
	"rgb_brightness_range": (0.95, 1.05),
	"rgb_contrast_range": (0.95, 1.05),
	"rgb_channel_gain_range": (0.99, 1.01),
	"rgb_noise_std": 0.005,
	"hdr_channel_scale_range": (0.98, 1.02),
	"hdr_noise_std": 0.005,

	# ---------------- 日志 / 保存 ----------------
	"log_every_batches": 20,       # 0 = 不写 batch 级日志
	"save_eval_predictions": True, # 保存 val/test 逐 patch 预测
	"save_plots": True,
	"overwrite_run": False,        # True 才会删除同名 run 目录
	"continue_on_error": True,     # 一个任务失败后是否继续下一个
}


# ============================================================================
# 二、通用工具
# ============================================================================

def now_string():
	return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def timestamp_string():
	return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_default(value):
	if isinstance(value, np.integer):
		return int(value)
	if isinstance(value, np.floating):
		return float(value)
	if isinstance(value, np.ndarray):
		return value.tolist()
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, tuple):
		return list(value)
	if isinstance(value, set):
		return sorted(value)
	return str(value)


def json_dump(path, obj):
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as output_file:
		json.dump(obj, output_file, ensure_ascii=False, indent=2, default=json_default)


def sha256_file(path):
	digest = hashlib.sha256()
	with Path(path).open("rb") as input_file:
		for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def format_seconds(seconds):
	seconds = float(seconds)
	if seconds < 60:
		return f"{seconds:.1f}s"
	if seconds < 3600:
		return f"{seconds / 60:.2f}min"
	return f"{seconds / 3600:.2f}h"


def setup_logger(run_dir, task):
	logger = logging.getLogger(f"train.{task}.{run_dir.name}")
	for handler in list(logger.handlers):
		handler.close()
		logger.removeHandler(handler)
	logger.setLevel(logging.INFO)
	logger.propagate = False
	formatter = logging.Formatter(
		"%(asctime)s | %(levelname)s | %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)
	file_handler = logging.FileHandler(run_dir / "training.log", encoding="utf-8")
	file_handler.setFormatter(formatter)
	stream_handler = logging.StreamHandler()
	stream_handler.setFormatter(formatter)
	logger.addHandler(file_handler)
	logger.addHandler(stream_handler)
	return logger


def set_seed(seed, deterministic, cudnn_benchmark):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	if deterministic:
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
	else:
		torch.backends.cudnn.deterministic = False
		torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


def resolve_device(config):
	requested = str(config["device"]).lower()
	if requested == "auto":
		return torch.device("cuda" if torch.cuda.is_available() else "cpu")
	return torch.device(requested)


def load_model_class(model_path):
	model_path = Path(model_path)
	if not model_path.is_file():
		raise FileNotFoundError(f"找不到模型文件: {model_path}")
	spec = importlib.util.spec_from_file_location("tobacco_dual_input_model", model_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"无法加载模型文件: {model_path}")
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	if not hasattr(module, "DualInputModel"):
		raise AttributeError(f"model.py 中没有 DualInputModel: {model_path}")
	return module.DualInputModel


def worker_init_fn(worker_id, base_seed):
	seed = int(base_seed) + int(worker_id)
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)


def autocast_context(device, amp_dtype):
	if amp_dtype is None:
		return nullcontext()
	return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def resolve_amp(device, config, logger):
	amp_name = str(config["amp"]).lower()
	if amp_name == "none":
		return None, None
	if device.type != "cuda":
		logger.warning("AMP 只在 CUDA 上启用，当前 device=%s，已自动关闭 AMP", device)
		return None, None
	if amp_name == "bf16":
		if torch.cuda.is_bf16_supported():
			logger.info("AMP: bfloat16")
			return torch.bfloat16, None
		logger.warning("当前 GPU 不支持 bfloat16，自动退回 float16")
		return torch.float16, torch.amp.GradScaler("cuda", enabled=True)
	if amp_name == "fp16":
		logger.info("AMP: float16 + GradScaler")
		return torch.float16, torch.amp.GradScaler("cuda", enabled=True)
	raise ValueError(f"未知 amp 设置: {config['amp']}（可选 bf16/fp16/none）")


# ============================================================================
# 三、数据集
# ============================================================================

class PatchDataset(Dataset):
	"""按需从 npy memmap 读取 patch，避免把大数组整体载入内存。

	每个样本返回：
		hdr: (30, 16, 16) float32
		png: (3, 16, 16) float32
		label: int64
		array_index: int64（在原 split 数组中的下标，便于回查 sample_id/坐标）
	"""

	def __init__(
		self,
		task_dir,
		split,
		config,
		max_samples=0,
		augment=False,
		hdr_mean=None,
		hdr_std=None,
	):
		self.task_dir = Path(task_dir)
		self.split = split
		self.config = config
		self.augment = augment
		self.hdr_mean = hdr_mean
		self.hdr_std = hdr_std
		self._cache = {}
		if int(config["array_cache_size"]) < 1:
			raise ValueError("array_cache_size 必须 >= 1")

		split_dir = self.task_dir / split
		self.png_path = split_dir / "png_patches.npy"
		self.hdr_path = split_dir / "hdr_pca_patches.npy"
		if not self.png_path.is_file() or not self.hdr_path.is_file():
			raise FileNotFoundError(f"缺少 {split} 数据: {split_dir}")

		self.labels = np.load(split_dir / "labels.npy")
		self.sample_ids = np.load(split_dir / "sample_ids.npy")
		self.patch_xy = np.load(split_dir / "patch_xy.npy")
		self.patch_index = np.load(split_dir / "patch_index.npy")

		png_memmap = np.load(self.png_path, mmap_mode="r")
		hdr_memmap = np.load(self.hdr_path, mmap_mode="r")
		self.png_shape = tuple(int(v) for v in png_memmap.shape)
		self.hdr_shape = tuple(int(v) for v in hdr_memmap.shape)
		self.png_dtype = str(png_memmap.dtype)
		self.hdr_dtype = str(hdr_memmap.dtype)

		total = len(self.labels)
		if self.png_shape != (total, 16, 16, 3):
			raise ValueError(f"{split} PNG shape 异常: {self.png_shape}")
		if self.hdr_shape != (total, 16, 16, int(config["hdr_channels"])):
			raise ValueError(f"{split} HDR shape 异常: {self.hdr_shape}")
		if len(self.sample_ids) != total or len(self.patch_xy) != total:
			raise ValueError(f"{split} 元数据长度不一致")
		if len(self.patch_index) != total:
			raise ValueError(f"{split} patch_index 长度不一致")

		limit = int(max_samples)
		self.length = total if limit <= 0 else min(total, limit)
		if self.length <= 0:
			raise ValueError(f"{split} 数据集为空")

		del png_memmap, hdr_memmap

	def __len__(self):
		return self.length

	def _load_array(self, path):
		path = str(path)
		if path in self._cache:
			return self._cache[path]
		while len(self._cache) >= int(self.config["array_cache_size"]):
			self._cache.pop(next(iter(self._cache)))
		array = np.load(path, mmap_mode="r")
		self._cache[path] = array
		return array

	def _normalize_hdr(self, hdr):
		mode = str(self.config["hdr_normalize"]).lower()
		if mode == "per_patch_minmax":
			minimum = float(hdr.min())
			maximum = float(hdr.max())
			if maximum > minimum:
				hdr = (hdr - minimum) / (maximum - minimum)
			return hdr
		if mode == "global_standard":
			if self.hdr_mean is None or self.hdr_std is None:
				raise ValueError("global_standard 需要 hdr_mean/hdr_std")
			return (hdr - self.hdr_mean[None, None, :]) / self.hdr_std[None, None, :]
		if mode == "none":
			return hdr
		raise ValueError(f"未知 hdr_normalize: {mode}")

	def _augment(self, hdr, png):
		config = self.config
		if random.random() < float(config["horizontal_flip_prob"]):
			hdr = torch.flip(hdr, dims=[2])
			png = torch.flip(png, dims=[2])
		if random.random() < float(config["vertical_flip_prob"]):
			hdr = torch.flip(hdr, dims=[1])
			png = torch.flip(png, dims=[1])
		if random.random() < float(config["rotate_90_prob"]):
			k = random.randint(1, 3)
			hdr = torch.rot90(hdr, k, dims=[1, 2])
			png = torch.rot90(png, k, dims=[1, 2])

		brightness = random.uniform(*config["rgb_brightness_range"])
		contrast = random.uniform(*config["rgb_contrast_range"])
		png_mean = png.mean(dim=(1, 2), keepdim=True)
		png = (png - png_mean) * contrast + png_mean
		png = png * brightness
		channel_gain = torch.empty(3, 1, 1)
		for channel in range(3):
			channel_gain[channel, 0, 0] = random.uniform(
				*config["rgb_channel_gain_range"]
			)
		png = png * channel_gain
		png = png + torch.randn_like(png) * float(config["rgb_noise_std"])
		png = png.clamp(0.0, 1.0)

		channel_scale = torch.empty(hdr.shape[0], 1, 1)
		for channel in range(hdr.shape[0]):
			channel_scale[channel, 0, 0] = random.uniform(
				*config["hdr_channel_scale_range"]
			)
		hdr = hdr * channel_scale
		channel_std = hdr.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
		hdr = hdr + torch.randn_like(hdr) * channel_std * float(
			config["hdr_noise_std"]
		)
		return hdr, png

	def __getitem__(self, index):
		array_index = int(index)
		hdr = np.array(self._load_array(self.hdr_path)[array_index], copy=True)
		png = np.array(self._load_array(self.png_path)[array_index], copy=True)
		hdr = hdr.astype(np.float32, copy=False)
		png = png.astype(np.float32, copy=False)

		hdr = self._normalize_hdr(hdr)
		if bool(self.config["png_scale"]):
			png = png / 255.0
		png = np.clip(png, 0.0, 1.0)

		hdr = np.ascontiguousarray(hdr.transpose(2, 0, 1))
		png = np.ascontiguousarray(png.transpose(2, 0, 1))
		hdr = torch.from_numpy(hdr)
		png = torch.from_numpy(png)

		if self.augment:
			hdr, png = self._augment(hdr, png)

		label = int(self.labels[array_index])
		return (
			hdr,
			png,
			torch.tensor(label, dtype=torch.long),
			torch.tensor(array_index, dtype=torch.long),
		)


def make_loader(dataset, config, training, device):
	num_workers = int(config["num_workers"])
	loader_kwargs = {
		"batch_size": int(config["batch_size"] if training else config["eval_batch_size"]),
		"shuffle": bool(training),
		"drop_last": bool(config["train_drop_last"]) if training else False,
		"num_workers": num_workers,
		"pin_memory": bool(config["pin_memory"]) and device.type == "cuda",
		"worker_init_fn": functools.partial(
			worker_init_fn, base_seed=int(config["seed"])
		),
		"generator": torch.Generator().manual_seed(int(config["seed"])),
	}
	if num_workers > 0:
		loader_kwargs["persistent_workers"] = bool(config["persistent_workers"])
		loader_kwargs["prefetch_factor"] = int(config["prefetch_factor"])
	return DataLoader(dataset, **loader_kwargs)


def compute_hdr_stats(train_hdr_path, channels, chunk_size=4096):
	"""用训练集 HDR-PCA patch 逐通道计算均值/标准差（用于 global_standard）。"""
	array = np.load(train_hdr_path, mmap_mode="r")
	total = np.zeros(channels, dtype=np.float64)
	total_squared = np.zeros(channels, dtype=np.float64)
	count = 0
	for start in range(0, array.shape[0], chunk_size):
		chunk = np.asarray(array[start:start + chunk_size], dtype=np.float64)
		total += chunk.sum(axis=(0, 1, 2))
		total_squared += np.square(chunk).sum(axis=(0, 1, 2))
		count += chunk.shape[0] * chunk.shape[1] * chunk.shape[2]
	mean = total / max(1, count)
	variance = np.maximum(total_squared / max(1, count) - np.square(mean), 1e-12)
	std = np.sqrt(variance)
	return mean.astype(np.float32), std.astype(np.float32)


# ============================================================================
# 四、指标与结果保存
# ============================================================================

def compute_metrics(targets, predictions, class_names):
	targets = np.asarray(targets, dtype=np.int64)
	predictions = np.asarray(predictions, dtype=np.int64)
	class_count = len(class_names)
	confusion = np.zeros((class_count, class_count), dtype=np.int64)
	for target, prediction in zip(targets, predictions):
		confusion[int(target), int(prediction)] += 1

	total = int(confusion.sum())
	correct = int(np.trace(confusion))
	per_class = []
	for index, class_name in enumerate(class_names):
		true_positive = int(confusion[index, index])
		false_positive = int(confusion[:, index].sum() - true_positive)
		false_negative = int(confusion[index, :].sum() - true_positive)
		precision = (
			true_positive / (true_positive + false_positive)
			if true_positive + false_positive
			else 0.0
		)
		recall = (
			true_positive / (true_positive + false_negative)
			if true_positive + false_negative
			else 0.0
		)
		f1 = (
			2 * precision * recall / (precision + recall)
			if precision + recall
			else 0.0
		)
		per_class.append({
			"class": str(class_name),
			"precision": float(precision),
			"recall": float(recall),
			"f1": float(f1),
			"support": int(confusion[index, :].sum()),
		})

	macro_precision = float(np.mean([row["precision"] for row in per_class]))
	macro_recall = float(np.mean([row["recall"] for row in per_class]))
	macro_f1 = float(np.mean([row["f1"] for row in per_class]))
	weighted_f1 = (
		sum(row["f1"] * row["support"] for row in per_class) / total
		if total
		else 0.0
	)
	accuracy = correct / total if total else 0.0
	return {
		"accuracy": float(accuracy),
		"micro_precision": float(accuracy),
		"micro_recall": float(accuracy),
		"micro_f1": float(accuracy),
		"macro_precision": macro_precision,
		"macro_recall": macro_recall,
		"macro_f1": macro_f1,
		"weighted_f1": float(weighted_f1),
		"support": total,
		"per_class": per_class,
		"confusion_matrix": confusion.tolist(),
	}


def save_confusion_csv(path, class_names, confusion):
	with Path(path).open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.writer(output_file)
		writer.writerow(["真实\\预测", *class_names])
		for class_name, row in zip(class_names, confusion):
			writer.writerow([class_name, *[int(v) for v in row]])


def save_per_class_csv(path, per_class):
	with Path(path).open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(
			output_file,
			fieldnames=("class", "precision", "recall", "f1", "support"),
		)
		writer.writeheader()
		for row in per_class:
			writer.writerow(row)


def save_predictions_csv(
	path,
	dataset,
	indices,
	targets,
	predictions,
	probabilities,
	class_names,
):
	path = Path(path)
	confidence = probabilities.max(axis=1)
	fieldnames = (
		"array_index",
		"sample_id",
		"patch_index",
		"x",
		"y",
		"true_index",
		"true_label",
		"predicted_index",
		"predicted_label",
		"confidence",
		"correct",
		*[f"prob_{name}" for name in class_names],
	)
	with path.open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		for row_index, array_index in enumerate(indices):
			array_index = int(array_index)
			x0, y0 = dataset.patch_xy[array_index]
			true_index = int(targets[row_index])
			predicted_index = int(predictions[row_index])
			row = {
				"array_index": array_index,
				"sample_id": str(dataset.sample_ids[array_index]),
				"patch_index": int(dataset.patch_index[array_index]),
				"x": int(x0),
				"y": int(y0),
				"true_index": true_index,
				"true_label": class_names[true_index],
				"predicted_index": predicted_index,
				"predicted_label": class_names[predicted_index],
				"confidence": float(confidence[row_index]),
				"correct": int(true_index == predicted_index),
			}
			for class_index, class_name in enumerate(class_names):
				row[f"prob_{class_name}"] = float(probabilities[row_index, class_index])
			writer.writerow(row)


def save_plots(
	history,
	batch_history_path,
	val_metrics,
	test_metrics,
	class_names,
	dataset_info,
	plots_dir,
	logger,
):
	"""训练结束后绘制训练曲线、混淆矩阵、逐类指标、类别分布和总览图。"""
	plots_dir = Path(plots_dir)
	plots_dir.mkdir(parents=True, exist_ok=True)
	saved_paths = []
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt

		plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
		plt.rcParams["axes.unicode_minus"] = False

		if not history:
			logger.warning("history 为空，跳过训练曲线")
			return saved_paths

		epochs = [row["epoch"] for row in history]
		train_loss = [row["train_loss"] for row in history]
		val_loss = [row["val_loss"] for row in history]
		train_acc = [row["train_accuracy"] for row in history]
		val_acc = [row["val_accuracy"] for row in history]
		val_f1 = [row["val_macro_f1"] for row in history]
		val_precision = [row["val_macro_precision"] for row in history]
		val_recall = [row["val_macro_recall"] for row in history]
		learning_rates = [row["lr"] for row in history]
		epoch_times = [row["epoch_time_sec"] for row in history]

		def save_figure(figure, filename):
			path = plots_dir / filename
			figure.tight_layout()
			figure.savefig(path, dpi=150, bbox_inches="tight")
			plt.close(figure)
			saved_paths.append(str(path))

		def plot_series(series, ylabel, title, filename):
			figure = plt.figure(figsize=(8, 5))
			for values, label, style in series:
				plt.plot(epochs, values, label=label, **style)
			plt.xlabel("epoch")
			plt.ylabel(ylabel)
			plt.title(title)
			plt.grid(True, alpha=0.3)
			plt.legend()
			save_figure(figure, filename)

		plot_series(
			[
				(train_loss, "train_loss", {}),
				(val_loss, "val_loss", {}),
			],
			"loss",
			"Training / validation loss",
			"loss.png",
		)
		plot_series(
			[
				(train_acc, "train_accuracy", {}),
				(val_acc, "val_accuracy", {}),
			],
			"accuracy",
			"Training / validation accuracy",
			"accuracy.png",
		)
		plot_series(
			[
				(val_f1, "val_macro_f1", {}),
				(val_precision, "val_macro_precision", {"linestyle": "--"}),
				(val_recall, "val_macro_recall", {"linestyle": ":"}),
			],
			"score",
			"Validation macro metrics",
			"macro_f1.png",
		)
		plot_series(
			[(learning_rates, "learning_rate", {})],
			"learning rate",
			"Learning rate",
			"learning_rate.png",
		)
		plot_series(
			[(epoch_times, "epoch_time_sec", {})],
			"seconds",
			"Epoch time",
			"epoch_time.png",
		)

		batch_rows = []
		if Path(batch_history_path).is_file():
			with Path(batch_history_path).open(
				"r", encoding="utf-8-sig", newline=""
			) as batch_file:
				reader = csv.DictReader(batch_file)
				for row in reader:
					try:
						batch_rows.append({
							"epoch": int(row["epoch"]),
							"batch": int(row["batch"]),
							"loss": float(row["loss"]),
							"accuracy": float(row["accuracy"]),
							"lr": float(row["lr"]),
						})
					except (KeyError, TypeError, ValueError):
						continue

		if batch_rows:
			batch_losses = np.asarray(
				[row["loss"] for row in batch_rows], dtype=np.float64
			)
			figure = plt.figure(figsize=(10, 5))
			plt.plot(
				np.arange(1, len(batch_losses) + 1),
				batch_losses,
				label="batch loss",
				alpha=0.35,
			)
			window = max(1, min(200, len(batch_losses) // 100))
			if window > 1:
				moving = np.convolve(
					batch_losses, np.ones(window) / window, mode="valid"
				)
				plt.plot(
					np.arange(window, len(batch_losses) + 1),
					moving,
					label=f"moving average ({window})",
				)
			plt.xlabel("logged batch")
			plt.ylabel("loss")
			plt.title("Batch-level training loss")
			plt.grid(True, alpha=0.3)
			plt.legend()
			save_figure(figure, "batch_loss.png")

		def plot_confusion(confusion, title, filename):
			confusion = np.asarray(confusion)
			figure = plt.figure(
				figsize=(max(5, len(class_names) * 1.2), max(4, len(class_names)))
			)
			image = plt.imshow(confusion, cmap="Blues")
			plt.colorbar(image)
			plt.xticks(range(len(class_names)), class_names, rotation=30, ha="right")
			plt.yticks(range(len(class_names)), class_names)
			plt.xlabel("predicted")
			plt.ylabel("true")
			plt.title(title)
			for row_index in range(confusion.shape[0]):
				for col_index in range(confusion.shape[1]):
					plt.text(
						col_index,
						row_index,
						str(int(confusion[row_index, col_index])),
						ha="center",
						va="center",
						fontsize=8,
					)
			save_figure(figure, filename)

		if val_metrics:
			plot_confusion(
				val_metrics["confusion_matrix"],
				"Validation confusion matrix",
				"val_confusion_matrix.png",
			)
		plot_confusion(
			test_metrics["confusion_matrix"],
			"Test confusion matrix",
			"test_confusion_matrix.png",
		)

		def plot_per_class(metrics, title, filename):
			per_class = metrics["per_class"]
			names = [row["class"] for row in per_class]
			precision = [row["precision"] for row in per_class]
			recall = [row["recall"] for row in per_class]
			f1 = [row["f1"] for row in per_class]
			x = np.arange(len(names))
			width = 0.25
			figure = plt.figure(figsize=(max(7, len(names) * 1.6), 5))
			plt.bar(x - width, precision, width, label="precision")
			plt.bar(x, recall, width, label="recall")
			plt.bar(x + width, f1, width, label="F1")
			plt.xticks(x, names, rotation=20, ha="right")
			plt.ylim(0.0, 1.05)
			plt.ylabel("score")
			plt.title(title)
			plt.grid(True, axis="y", alpha=0.3)
			plt.legend()
			save_figure(figure, filename)

		plot_per_class(
			test_metrics,
			"Test per-class metrics",
			"test_per_class_metrics.png",
		)
		if val_metrics:
			plot_per_class(
				val_metrics,
				"Validation per-class metrics",
				"val_per_class_metrics.png",
			)

		split_names = ("train", "val", "test")
		splits = dataset_info.get("splits", {})
		if all(name in splits for name in split_names):
			x = np.arange(len(class_names))
			width = 0.25
			figure = plt.figure(figsize=(max(7, len(class_names) * 1.6), 5))
			for index, split_name in enumerate(split_names):
				counts = [
					splits[split_name]["class_counts"].get(name, 0)
					for name in class_names
				]
				plt.bar(
					x + (index - 1) * width,
					counts,
					width,
					label=split_name,
				)
			plt.xticks(x, class_names, rotation=20, ha="right")
			plt.ylabel("patch count")
			plt.title("Class distribution by split")
			plt.grid(True, axis="y", alpha=0.3)
			plt.legend()
			save_figure(figure, "class_distribution.png")

		# 2x3 总览图
		figure, axes = plt.subplots(2, 3, figsize=(18, 9))
		axes[0, 0].plot(epochs, train_loss, label="train")
		axes[0, 0].plot(epochs, val_loss, label="val")
		axes[0, 0].set_title("loss")
		axes[0, 0].set_xlabel("epoch")
		axes[0, 0].legend()
		axes[0, 1].plot(epochs, train_acc, label="train")
		axes[0, 1].plot(epochs, val_acc, label="val")
		axes[0, 1].set_title("accuracy")
		axes[0, 1].set_xlabel("epoch")
		axes[0, 1].legend()
		axes[0, 2].plot(epochs, val_f1, label="macro F1")
		axes[0, 2].set_title("validation macro F1")
		axes[0, 2].set_xlabel("epoch")
		axes[0, 2].legend()
		axes[1, 0].plot(epochs, learning_rates)
		axes[1, 0].set_title("learning rate")
		axes[1, 0].set_xlabel("epoch")
		axes[1, 1].plot(epochs, epoch_times)
		axes[1, 1].set_title("epoch time (s)")
		axes[1, 1].set_xlabel("epoch")
		if batch_rows:
			batch_losses = np.asarray(
				[row["loss"] for row in batch_rows], dtype=np.float64
			)
			axes[1, 2].plot(
				np.arange(1, len(batch_losses) + 1), batch_losses, alpha=0.35
			)
			window = max(1, min(200, len(batch_losses) // 100))
			if window > 1:
				moving = np.convolve(
					batch_losses, np.ones(window) / window, mode="valid"
				)
				axes[1, 2].plot(
					np.arange(window, len(batch_losses) + 1), moving
				)
			axes[1, 2].set_title("batch loss")
			axes[1, 2].set_xlabel("logged batch")
		else:
			axes[1, 2].axis("off")
		for axis in axes.flat:
			axis.grid(True, alpha=0.25)
		save_figure(figure, "training_dashboard.png")

		logger.info("已保存训练图: %s", plots_dir)
		for path in saved_paths:
			logger.info("  %s", path)
		return saved_paths
	except Exception as exc:  # noqa: BLE001
		logger.warning("保存图片失败: %s", exc)
		return saved_paths


def save_checkpoint(
	path,
	model,
	optimizer,
	scheduler,
	epoch,
	best_metric_name,
	best_metric_value,
	val_metrics,
	class_names,
	task,
	config,
	hdr_stats,
	model_kwargs,
):
	path = Path(path)
	checkpoint = {
		"model_state_dict": model.state_dict(),
		"optimizer_state_dict": optimizer.state_dict(),
		"scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
		"epoch": int(epoch),
		"best_metric_name": str(best_metric_name),
		"best_metric_value": float(best_metric_value),
		"val_metrics": val_metrics,
		"class_names": list(class_names),
		"target_column": str(task),
		"config": config,
		"hdr_stats": hdr_stats,
		"model_kwargs": model_kwargs,
		"torch_version": torch.__version__,
		"saved_at": now_string(),
	}
	temporary_path = path.parent / (path.name + ".tmp")
	torch.save(checkpoint, temporary_path)
	os.replace(temporary_path, path)


def append_global_summary(output_root, summary):
	output_root = Path(output_root)
	output_root.mkdir(parents=True, exist_ok=True)
	fieldnames = (
		"timestamp",
		"target_column",
		"run_name",
		"status",
		"best_epoch",
		"best_val_accuracy",
		"best_val_macro_f1",
		"test_accuracy",
		"test_macro_f1",
		"test_loss",
		"duration_sec",
		"best_model",
		"error",
	)
	csv_path = output_root / "summary.csv"
	is_new = not csv_path.exists() or csv_path.stat().st_size == 0
	with csv_path.open(
		"w" if is_new else "a",
		encoding="utf-8-sig" if is_new else "utf-8",
		newline="",
	) as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		if is_new:
			writer.writeheader()
		csv_row = {}
		for key in fieldnames:
			value = summary.get(key, "")
			if key == "error" and isinstance(value, str) and value.strip():
				value = value.strip().splitlines()[-1]
			csv_row[key] = value
		writer.writerow(csv_row)

	json_path = output_root / "summary.json"
	records = []
	if json_path.is_file():
		try:
			records = json.loads(json_path.read_text(encoding="utf-8"))
		except Exception:  # noqa: BLE001
			records = []
	if not isinstance(records, list):
		records = [records]
	records.append(summary)
	json_dump(json_path, records)


def append_error_log(output_root, task, error_text):
	output_root = Path(output_root)
	output_root.mkdir(parents=True, exist_ok=True)
	with (output_root / "errors.log").open("a", encoding="utf-8") as error_file:
		error_file.write("=" * 100 + "\n")
		error_file.write(f"{now_string()} | task={task}\n")
		error_file.write(error_text.rstrip() + "\n\n")


# ============================================================================
# 五、训练与评估
# ============================================================================

def train_one_epoch(
	model,
	loader,
	criterion,
	optimizer,
	scaler,
	device,
	config,
	epoch,
	logger,
	batch_writer,
	batch_file,
	amp_dtype,
):
	model.train()
	total_loss = 0.0
	total_correct = 0
	total_samples = 0
	accumulation = max(1, int(config["grad_accum_steps"]))
	batch_count = len(loader)
	optimizer.zero_grad(set_to_none=True)

	for batch_index, (hdr, png, target, _) in enumerate(loader, start=1):
		hdr = hdr.to(device, non_blocking=True)
		png = png.to(device, non_blocking=True)
		target = target.to(device, non_blocking=True)

		with autocast_context(device, amp_dtype):
			logits = model(hdr, png)
			loss = criterion(logits, target)

		raw_loss = float(loss.detach().item())
		scaled_loss = loss / accumulation
		if scaler is not None:
			scaler.scale(scaled_loss).backward()
		else:
			scaled_loss.backward()

		should_step = (batch_index % accumulation == 0) or (batch_index == batch_count)
		if should_step:
			if float(config["grad_clip_norm"]) > 0:
				if scaler is not None:
					scaler.unscale_(optimizer)
				torch.nn.utils.clip_grad_norm_(
					model.parameters(), float(config["grad_clip_norm"])
				)
			if scaler is not None:
				scaler.step(optimizer)
				scaler.update()
			else:
				optimizer.step()
			optimizer.zero_grad(set_to_none=True)

		batch_size = int(target.size(0))
		total_loss += raw_loss * batch_size
		total_correct += int((logits.argmax(dim=1) == target).sum().item())
		total_samples += batch_size

		if int(config["log_every_batches"]) > 0 and (
			batch_index % int(config["log_every_batches"]) == 0
			or batch_index == batch_count
		):
			learning_rate = float(optimizer.param_groups[0]["lr"])
			batch_writer.writerow({
				"epoch": int(epoch),
				"batch": int(batch_index),
				"loss": raw_loss,
				"accuracy": float(
					(logits.argmax(dim=1) == target).float().mean().item()
				),
				"lr": learning_rate,
				"batch_size": batch_size,
			})
			batch_file.flush()
			logger.info(
				"  epoch %03d batch %d/%d loss=%.6f acc=%.4f lr=%.3e",
				epoch,
				batch_index,
				batch_count,
				raw_loss,
				float((logits.argmax(dim=1) == target).float().mean().item()),
				learning_rate,
			)

	return (
		total_loss / max(1, total_samples),
		total_correct / max(1, total_samples),
	)


def evaluate(model, loader, criterion, device, config, class_names, amp_dtype):
	model.eval()
	total_loss = 0.0
	total_samples = 0
	correct = 0
	targets = []
	predictions = []
	probability_batches = []
	indices = []

	with torch.inference_mode():
		for hdr, png, target, index in loader:
			hdr = hdr.to(device, non_blocking=True)
			png = png.to(device, non_blocking=True)
			target = target.to(device, non_blocking=True)
			with autocast_context(device, amp_dtype):
				logits = model(hdr, png)
				loss = criterion(logits, target)

			probabilities = torch.softmax(logits.float(), dim=1)
			predicted = probabilities.argmax(dim=1)
			batch_size = int(target.size(0))
			total_loss += float(loss.item()) * batch_size
			total_samples += batch_size
			correct += int((predicted == target).sum().item())
			targets.extend(target.detach().cpu().tolist())
			predictions.extend(predicted.detach().cpu().tolist())
			probability_batches.append(probabilities.detach().cpu().numpy())
			indices.extend(index.detach().cpu().tolist())

	metrics = compute_metrics(targets, predictions, class_names)
	metrics["loss"] = total_loss / max(1, total_samples)
	metrics["accuracy"] = correct / max(1, total_samples)
	if probability_batches:
		probability_array = np.concatenate(probability_batches, axis=0)
	else:
		probability_array = np.empty((0, len(class_names)), dtype=np.float32)
	return (
		metrics,
		np.asarray(targets, dtype=np.int64),
		np.asarray(predictions, dtype=np.int64),
		probability_array,
		np.asarray(indices, dtype=np.int64),
	)


def build_optimizer(model, config):
	name = str(config["optimizer"]).lower()
	parameters = model.parameters()
	if name == "adamw":
		return torch.optim.AdamW(
			parameters,
			lr=float(config["learning_rate"]),
			betas=tuple(config["betas"]),
			eps=float(config["eps"]),
			weight_decay=float(config["weight_decay"]),
		)
	if name == "adam":
		return torch.optim.Adam(
			parameters,
			lr=float(config["learning_rate"]),
			betas=tuple(config["betas"]),
			eps=float(config["eps"]),
			weight_decay=float(config["weight_decay"]),
		)
	if name == "sgd":
		return torch.optim.SGD(
			parameters,
			lr=float(config["learning_rate"]),
			momentum=float(config["momentum"]),
			weight_decay=float(config["weight_decay"]),
			nesterov=bool(config["nesterov"]),
		)
	raise ValueError(f"未知 optimizer: {config['optimizer']}")


def build_scheduler(optimizer, config):
	name = str(config["scheduler"]).lower()
	epochs = int(config["epochs"])
	warmup_epochs = int(config["warmup_epochs"])
	if name == "cosine":
		if warmup_epochs > 0:
			warmup = torch.optim.lr_scheduler.LinearLR(
				optimizer,
				start_factor=float(config["warmup_start_factor"]),
				total_iters=warmup_epochs,
			)
			cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
				optimizer,
				T_max=max(1, epochs - warmup_epochs),
				eta_min=float(config["min_lr"]),
			)
			return torch.optim.lr_scheduler.SequentialLR(
				optimizer,
				schedulers=[warmup, cosine],
				milestones=[warmup_epochs],
			)
		return torch.optim.lr_scheduler.CosineAnnealingLR(
			optimizer,
			T_max=max(1, epochs),
			eta_min=float(config["min_lr"]),
		)
	if name == "step":
		return torch.optim.lr_scheduler.StepLR(
			optimizer,
			step_size=int(config["step_size"]),
			gamma=float(config["step_gamma"]),
		)
	if name == "plateau":
		mode = "min" if str(config["monitor_metric"]) == "val_loss" else "max"
		return torch.optim.lr_scheduler.ReduceLROnPlateau(
			optimizer,
			mode=mode,
			factor=float(config["plateau_factor"]),
			patience=int(config["plateau_patience"]),
			min_lr=float(config["min_lr"]),
		)
	if name == "none":
		return None
	raise ValueError(f"未知 scheduler: {config['scheduler']}")


def build_dataset_info(task_dir, class_names, train_dataset, val_dataset, test_dataset, config):
	info = {
		"task": Path(task_dir).name,
		"task_dir": str(task_dir),
		"class_names": list(class_names),
		"label_mapping": {str(index): name for index, name in enumerate(class_names)},
		"num_classes": len(class_names),
		"image_size": int(config["image_size"]),
		"hdr_channels": int(config["hdr_channels"]),
		"hdr_normalize": str(config["hdr_normalize"]),
		"png_scale": bool(config["png_scale"]),
		"splits": {},
	}
	for split_name, dataset in (
		("train", train_dataset),
		("val", val_dataset),
		("test", test_dataset),
	):
		labels = dataset.labels[:dataset.length]
		counts = Counter(int(value) for value in labels)
		info["splits"][split_name] = {
			"count": int(dataset.length),
			"total_in_file": int(len(dataset.labels)),
			"class_counts": {
				name: int(counts.get(index, 0))
				for index, name in enumerate(class_names)
			},
			"png_shape": list(dataset.png_shape),
			"hdr_shape": list(dataset.hdr_shape),
			"png_dtype": dataset.png_dtype,
			"hdr_dtype": dataset.hdr_dtype,
			"png_file": str(dataset.png_path),
			"hdr_file": str(dataset.hdr_path),
			"labels_file": str(dataset.task_dir / split_name / "labels.npy"),
			"sample_ids_file": str(dataset.task_dir / split_name / "sample_ids.npy"),
			"patch_xy_file": str(dataset.task_dir / split_name / "patch_xy.npy"),
			"patch_index_file": str(dataset.task_dir / split_name / "patch_index.npy"),
		}
	try:
		class_leaf_counts = np.load(Path(task_dir) / "class_leaf_counts.npy")
		split_patch_counts = np.load(Path(task_dir) / "split_patch_counts.npy")
		info["task_metadata"] = {
			"class_leaf_counts": {
				name: int(count)
				for name, count in zip(class_names, class_leaf_counts.tolist())
			},
			"split_patch_counts": {
				split_name: {
					name: int(split_patch_counts[row_index, column_index])
					for column_index, name in enumerate(class_names)
				}
				for row_index, split_name in enumerate(("train", "val", "test"))
			},
		}
	except Exception:  # noqa: BLE001
		pass
	return info


def count_parameters(model):
	total = sum(parameter.numel() for parameter in model.parameters())
	trainable = sum(
		parameter.numel() for parameter in model.parameters() if parameter.requires_grad
	)
	return int(total), int(trainable)


# monitor_metric 是对外的配置名；evaluate() 返回的是内部指标名。
MONITOR_METRIC_KEYS = {
	"val_macro_f1": "macro_f1",
	"val_accuracy": "accuracy",
	"val_loss": "loss",
}


def metric_value(metrics, monitor_metric):
	key = MONITOR_METRIC_KEYS.get(str(monitor_metric))
	if key is None:
		raise ValueError(
			f"未知 monitor_metric: {monitor_metric}"
			"（可选 val_macro_f1/val_accuracy/val_loss）"
		)
	return float(metrics[key])


# ============================================================================
# 六、单任务训练
# ============================================================================

def train_task(task, config):
	start_time = time.time()
	start_time_string = now_string()
	output_root = Path(config["output_root"])
	run_name = str(config["run_name"]).strip() or timestamp_string()
	run_dir = output_root / task / run_name

	if run_dir.exists():
		if bool(config["overwrite_run"]):
			shutil.rmtree(run_dir)
		else:
			raise FileExistsError(
				f"run 目录已存在: {run_dir}；请修改 run_name 或设置 overwrite_run=True"
			)
	run_dir.mkdir(parents=True, exist_ok=True)
	logger = setup_logger(run_dir, task)
	logger.info("=" * 100)
	logger.info("任务: %s", task)
	logger.info("运行目录: %s", run_dir)
	logger.info("开始时间: %s", start_time_string)

	summary = {
		"timestamp": start_time_string,
		"target_column": task,
		"run_name": run_name,
		"run_dir": str(run_dir),
		"status": "running",
		"best_model": "",
		"error": "",
	}

	try:
		task_dir = Path(config["data_root"]) / task
		if not task_dir.is_dir():
			raise FileNotFoundError(f"找不到任务目录: {task_dir}")
		class_names = [
			str(value) for value in np.load(task_dir / "class_names.npy").tolist()
		]
		if not class_names:
			raise ValueError(f"{task} 的 class_names.npy 为空")
		if len(set(class_names)) != len(class_names):
			raise ValueError(f"{task} 的类别名重复: {class_names}")
		num_classes = len(class_names)
		if int(config["num_classes"]) not in (0, num_classes):
			raise ValueError(
				f"num_classes={config['num_classes']} 与 class_names 数量 {num_classes} 不一致"
			)
		if int(config["image_size"]) != 16:
			raise ValueError("model.py 的 PatchEmbedding 固定为 16x16，image_size 必须为 16")
		if int(config["hdr_channels"]) not in (20, 30, 40, 50, 60):
			raise ValueError("hdr_channels 必须为 20/30/40/50/60（PCA 扫描）")
		if int(config["epochs"]) < 1:
			raise ValueError("epochs 必须 >= 1")
		if int(config["batch_size"]) < 1 or int(config["eval_batch_size"]) < 1:
			raise ValueError("batch_size 和 eval_batch_size 必须 >= 1")
		if not bool(config["train_drop_last"]):
			logger.warning(
				"train_drop_last=False：如果最后一个 batch 只有 1 个样本，"
				"融合层的 BatchNorm1d 可能报错；建议保持 True"
			)

		device = resolve_device(config)
		set_seed(
			int(config["seed"]),
			bool(config["deterministic"]),
			bool(config["cudnn_benchmark"]),
		)
		if int(config["num_threads"]) > 0:
			torch.set_num_threads(int(config["num_threads"]))
		if device.type == "cuda":
			torch.backends.cuda.matmul.allow_tf32 = bool(config["tf32"])
			torch.backends.cudnn.allow_tf32 = bool(config["tf32"])

		DualInputModel = load_model_class(config["model_path"])

		hdr_mean = None
		hdr_std = None
		hdr_stats = None
		if str(config["hdr_normalize"]).lower() == "global_standard":
			logger.info("计算训练集 HDR-PCA 逐通道均值/标准差 ...")
			hdr_mean, hdr_std = compute_hdr_stats(
				task_dir / "train" / "hdr_pca_patches.npy",
				int(config["hdr_channels"]),
			)
			hdr_stats = {
				"mean": hdr_mean.tolist(),
				"std": hdr_std.tolist(),
			}
			np.savez(
				run_dir / "normalization_stats.npz",
				mean=hdr_mean,
				std=hdr_std,
			)

		train_dataset = PatchDataset(
			task_dir,
			"train",
			config,
			max_samples=int(config["max_train_samples"]),
			augment=bool(config["train_augment"]),
			hdr_mean=hdr_mean,
			hdr_std=hdr_std,
		)
		val_dataset = PatchDataset(
			task_dir,
			"val",
			config,
			max_samples=int(config["max_val_samples"]),
			augment=False,
			hdr_mean=hdr_mean,
			hdr_std=hdr_std,
		)
		test_dataset = PatchDataset(
			task_dir,
			"test",
			config,
			max_samples=int(config["max_test_samples"]),
			augment=False,
			hdr_mean=hdr_mean,
			hdr_std=hdr_std,
		)

		dataset_info = build_dataset_info(
			task_dir,
			class_names,
			train_dataset,
			val_dataset,
			test_dataset,
			config,
		)
		dataset_info["hdr_stats"] = hdr_stats
		json_dump(run_dir / "dataset_info.json", dataset_info)

		model_kwargs = {
			"num_classes": int(num_classes),
			"npy_in_channels": int(config["hdr_channels"]),
		}
		model = DualInputModel(**model_kwargs).to(device)
		total_parameters, trainable_parameters = count_parameters(model)
		with (run_dir / "model_summary.txt").open("w", encoding="utf-8") as model_file:
			model_file.write(f"Model: {model.__class__.__name__}\n\n")
			model_file.write(str(model))
			model_file.write(
				f"\n\nTotal parameters: {total_parameters:,}\n"
				f"Trainable parameters: {trainable_parameters:,}\n"
			)

		train_loader = make_loader(train_dataset, config, training=True, device=device)
		val_loader = make_loader(val_dataset, config, training=False, device=device)
		test_loader = make_loader(test_dataset, config, training=False, device=device)
		if len(train_loader) == 0:
			raise ValueError(
				f"{task} 训练集不足一个 batch（{len(train_dataset)} < {config['batch_size']}）"
			)
		if len(val_loader) == 0 or len(test_loader) == 0:
			raise ValueError(f"{task} 验证集或测试集为空")

		class_weights_tensor = None
		if str(config["class_weights"]).lower() == "inverse_frequency":
			label_counts = np.bincount(
				train_dataset.labels[:train_dataset.length],
				minlength=num_classes,
			).astype(np.float64)
			weights = label_counts.sum() / (
				num_classes * np.maximum(label_counts, 1.0)
			)
			class_weights_tensor = torch.tensor(
				weights, dtype=torch.float32, device=device
			)
			logger.info("类别权重: %s", [round(float(v), 6) for v in weights])
		elif str(config["class_weights"]).lower() != "none":
			raise ValueError(
				f"未知 class_weights: {config['class_weights']}（可选 none/inverse_frequency）"
			)

		criterion = nn.CrossEntropyLoss(
			weight=class_weights_tensor,
			label_smoothing=float(config["label_smoothing"]),
		)
		optimizer = build_optimizer(model, config)
		scheduler = build_scheduler(optimizer, config)
		amp_dtype, scaler = resolve_amp(device, config, logger)

		monitor_metric = str(config["monitor_metric"])
		if monitor_metric not in MONITOR_METRIC_KEYS:
			raise ValueError(
				f"未知 monitor_metric: {monitor_metric}"
				"（可选 val_macro_f1/val_accuracy/val_loss）"
			)
		monitor_mode = "min" if monitor_metric == "val_loss" else "max"
		best_metric_value = float("inf") if monitor_mode == "min" else float("-inf")
		best_metrics = {}
		best_epoch = 0
		epochs_without_improvement = 0
		early_stopped = False

		config_document = {
			"target_columns": (
				[TARGET_COLUMNS]
				if isinstance(TARGET_COLUMNS, str)
				else list(TARGET_COLUMNS)
			),
			"this_task": task,
			"config": config,
			"resolved": {
				"run_dir": str(run_dir),
				"device": str(device),
				"class_names": class_names,
				"num_classes": num_classes,
				"model_kwargs": model_kwargs,
				"model_path": str(config["model_path"]),
				"model_sha256": sha256_file(config["model_path"]),
				"hdr_stats": hdr_stats,
				"train_count": len(train_dataset),
				"val_count": len(val_dataset),
				"test_count": len(test_dataset),
				"total_parameters": total_parameters,
				"trainable_parameters": trainable_parameters,
				"monitor_metric": monitor_metric,
				"monitor_mode": monitor_mode,
				"start_time": start_time_string,
			},
		}
		json_dump(run_dir / "config.json", config_document)

		environment = {
			"python": sys.version,
			"platform": platform.platform(),
			"torch": torch.__version__,
			"cuda_available": bool(torch.cuda.is_available()),
			"cuda_version": torch.version.cuda,
			"cudnn_version": torch.backends.cudnn.version(),
			"gpu_name": (
				torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
			),
			"device": str(device),
			"cpu_count": os.cpu_count(),
			"numpy": np.__version__,
			"model_path": str(config["model_path"]),
			"model_sha256": sha256_file(config["model_path"]),
			"script_path": str(Path(__file__).resolve()),
			"argv": sys.argv,
			"start_time": start_time_string,
		}
		try:
			import matplotlib
			environment["matplotlib"] = matplotlib.__version__
		except Exception:  # noqa: BLE001
			environment["matplotlib"] = None
		json_dump(run_dir / "environment.json", environment)

		logger.info(
			"设备: %s | 类别: %s | train/val/test: %d/%d/%d",
			device,
			class_names,
			len(train_dataset),
			len(val_dataset),
			len(test_dataset),
		)
		logger.info(
			"模型参数量: total=%s, trainable=%s",
			f"{total_parameters:,}",
			f"{trainable_parameters:,}",
		)
		logger.info(
			"配置:\n%s",
			json.dumps(config, ensure_ascii=False, indent=2, default=json_default),
		)
		logger.info(
			"batch_size=%d, eval_batch_size=%d, epochs=%d, lr=%s, optimizer=%s, "
			"scheduler=%s, amp=%s, monitor=%s(%s)",
			int(config["batch_size"]),
			int(config["eval_batch_size"]),
			int(config["epochs"]),
			config["learning_rate"],
			config["optimizer"],
			config["scheduler"],
			config["amp"],
			monitor_metric,
			monitor_mode,
		)

		history_path = run_dir / "history.csv"
		batch_history_path = run_dir / "batch_history.csv"
		history_fieldnames = (
			"epoch",
			"lr",
			"train_loss",
			"train_accuracy",
			"val_loss",
			"val_accuracy",
			"val_macro_precision",
			"val_macro_recall",
			"val_macro_f1",
			"val_weighted_f1",
			"epoch_time_sec",
			"is_best",
			"best_metric_value",
		)
		batch_fieldnames = (
			"epoch",
			"batch",
			"loss",
			"accuracy",
			"lr",
			"batch_size",
		)

		best_model_path = run_dir / "best_model.pt"
		last_model_path = run_dir / "last_model.pt"
		history = []
		epochs_run = 0

		with history_path.open(
			"w", encoding="utf-8-sig", newline=""
		) as history_file, batch_history_path.open(
			"w", encoding="utf-8-sig", newline=""
		) as batch_file:
			history_writer = csv.DictWriter(
				history_file, fieldnames=history_fieldnames
			)
			history_writer.writeheader()
			history_file.flush()
			batch_writer = csv.DictWriter(batch_file, fieldnames=batch_fieldnames)
			batch_writer.writeheader()
			batch_file.flush()

			for epoch in range(1, int(config["epochs"]) + 1):
				epoch_start = time.time()
				epochs_run = epoch
				learning_rate = float(optimizer.param_groups[0]["lr"])
				train_loss, train_accuracy = train_one_epoch(
					model,
					train_loader,
					criterion,
					optimizer,
					scaler,
					device,
					config,
					epoch,
					logger,
					batch_writer,
					batch_file,
					amp_dtype,
				)
				val_metrics, _, _, _, _ = evaluate(
					model,
					val_loader,
					criterion,
					device,
					config,
					class_names,
					amp_dtype,
				)
				monitor_value = metric_value(val_metrics, monitor_metric)
				if monitor_mode == "max":
					improved = monitor_value > best_metric_value + 1e-9
				else:
					improved = monitor_value < best_metric_value - 1e-9

				if improved:
					best_metric_value = monitor_value
					best_metrics = val_metrics
					best_epoch = epoch
					epochs_without_improvement = 0
					save_checkpoint(
						best_model_path,
						model,
						optimizer,
						scheduler,
						epoch,
						monitor_metric,
						best_metric_value,
						val_metrics,
						class_names,
						task,
						config,
						hdr_stats,
						model_kwargs,
					)
					logger.info(
						"*** 新的最优模型: epoch=%d, %s=%.6f, val_accuracy=%.6f, "
						"val_macro_f1=%.6f -> %s",
						epoch,
						monitor_metric,
						best_metric_value,
						val_metrics["accuracy"],
						val_metrics["macro_f1"],
						best_model_path,
					)
				else:
					epochs_without_improvement += 1

				if bool(config["save_last_model"]):
					save_checkpoint(
						last_model_path,
						model,
						optimizer,
						scheduler,
						epoch,
						monitor_metric,
						best_metric_value,
						val_metrics,
						class_names,
						task,
						config,
						hdr_stats,
						model_kwargs,
					)

				epoch_time = time.time() - epoch_start
				history_row = {
					"epoch": epoch,
					"lr": learning_rate,
					"train_loss": float(train_loss),
					"train_accuracy": float(train_accuracy),
					"val_loss": float(val_metrics["loss"]),
					"val_accuracy": float(val_metrics["accuracy"]),
					"val_macro_precision": float(val_metrics["macro_precision"]),
					"val_macro_recall": float(val_metrics["macro_recall"]),
					"val_macro_f1": float(val_metrics["macro_f1"]),
					"val_weighted_f1": float(val_metrics["weighted_f1"]),
					"epoch_time_sec": float(epoch_time),
					"is_best": int(improved),
					"best_metric_value": float(best_metric_value),
				}
				history.append(history_row)
				history_writer.writerow(history_row)
				history_file.flush()

				logger.info(
					"epoch %03d/%d | lr=%.3e | train_loss=%.6f train_acc=%.4f | "
					"val_loss=%.6f val_acc=%.4f val_macro_f1=%.4f | "
					"best=%.6f | %.2fs",
					epoch,
					int(config["epochs"]),
					learning_rate,
					train_loss,
					train_accuracy,
					val_metrics["loss"],
					val_metrics["accuracy"],
					val_metrics["macro_f1"],
					best_metric_value,
					epoch_time,
				)

				if scheduler is not None:
					if str(config["scheduler"]).lower() == "plateau":
						scheduler.step(monitor_value)
					else:
						scheduler.step()

				if (
					int(config["early_stopping_patience"]) > 0
					and epochs_without_improvement
					>= int(config["early_stopping_patience"])
				):
					early_stopped = True
					logger.info(
						"早停: 连续 %d 个 epoch 没有提升（最佳 epoch=%d, %s=%.6f）",
						epochs_without_improvement,
						best_epoch,
						monitor_metric,
						best_metric_value,
					)
					break

		if not best_model_path.is_file():
			raise RuntimeError("训练结束但没有保存 best_model.pt")
		checkpoint = torch.load(
			best_model_path, map_location=device, weights_only=False
		)
		model.load_state_dict(checkpoint["model_state_dict"])
		logger.info("已加载最优模型: epoch=%d", int(checkpoint["epoch"]))

		val_metrics_best, val_targets, val_predictions, val_probabilities, val_indices = evaluate(
			model,
			val_loader,
			criterion,
			device,
			config,
			class_names,
			amp_dtype,
		)
		test_metrics, test_targets, test_predictions, test_probabilities, test_indices = evaluate(
			model,
			test_loader,
			criterion,
			device,
			config,
			class_names,
			amp_dtype,
		)

		val_metrics_document = {
			"target_column": task,
			"best_epoch": int(checkpoint["epoch"]),
			"best_model": str(best_model_path),
			"class_names": class_names,
			**val_metrics_best,
		}
		test_metrics_document = {
			"target_column": task,
			"best_epoch": int(checkpoint["epoch"]),
			"best_model": str(best_model_path),
			"class_names": class_names,
			**test_metrics,
		}
		json_dump(run_dir / "val_metrics.json", val_metrics_document)
		json_dump(run_dir / "test_metrics.json", test_metrics_document)
		save_per_class_csv(run_dir / "test_per_class.csv", test_metrics["per_class"])
		save_confusion_csv(
			run_dir / "test_confusion_matrix.csv",
			class_names,
			test_metrics["confusion_matrix"],
		)

		if bool(config["save_eval_predictions"]):
			save_predictions_csv(
				run_dir / "val_predictions.csv",
				val_dataset,
				val_indices,
				val_targets,
				val_predictions,
				val_probabilities,
				class_names,
			)
			save_predictions_csv(
				run_dir / "test_predictions.csv",
				test_dataset,
				test_indices,
				test_targets,
				test_predictions,
				test_probabilities,
				class_names,
			)

		plot_files = []
		if bool(config["save_plots"]):
			plot_files = save_plots(
				history,
				batch_history_path,
				val_metrics_best,
				test_metrics,
				class_names,
				dataset_info,
				run_dir / "plots",
				logger,
			)

		logger.info(
			"测试集: loss=%.6f accuracy=%.6f macro_f1=%.6f weighted_f1=%.6f",
			test_metrics["loss"],
			test_metrics["accuracy"],
			test_metrics["macro_f1"],
			test_metrics["weighted_f1"],
		)
		for row in test_metrics["per_class"]:
			logger.info(
				"  %s: precision=%.4f recall=%.4f f1=%.4f support=%d",
				row["class"],
				row["precision"],
				row["recall"],
				row["f1"],
				row["support"],
			)

		summary.update({
			"status": "completed",
			"best_epoch": int(best_epoch),
			"best_metric_name": monitor_metric,
			"best_metric_value": float(best_metric_value),
			"best_val_metrics": best_metrics,
			"final_val_metrics": val_metrics_best,
			"test_metrics": test_metrics,
			"best_val_accuracy": float(best_metrics.get("accuracy", 0.0)),
			"best_val_macro_f1": float(best_metrics.get("macro_f1", 0.0)),
			"test_accuracy": float(test_metrics["accuracy"]),
			"test_macro_f1": float(test_metrics["macro_f1"]),
			"test_loss": float(test_metrics["loss"]),
			"best_model": str(best_model_path),
			"last_model": str(last_model_path) if last_model_path.is_file() else "",
			"history_csv": str(history_path),
			"batch_history_csv": str(batch_history_path),
			"config_json": str(run_dir / "config.json"),
			"environment_json": str(run_dir / "environment.json"),
			"dataset_info_json": str(run_dir / "dataset_info.json"),
			"model_summary_txt": str(run_dir / "model_summary.txt"),
			"training_log": str(run_dir / "training.log"),
			"val_metrics_json": str(run_dir / "val_metrics.json"),
			"test_metrics_json": str(run_dir / "test_metrics.json"),
			"plots_dir": str(run_dir / "plots"),
			"plot_files": plot_files,
			"epochs_run": int(epochs_run),
			"early_stopped": bool(early_stopped),
			"duration_sec": float(time.time() - start_time),
			"end_time": now_string(),
			"error": "",
		})
		logger.info(
			"任务完成: best_epoch=%d, %s=%.6f, test_accuracy=%.6f, test_macro_f1=%.6f",
			best_epoch,
			monitor_metric,
			best_metric_value,
			test_metrics["accuracy"],
			test_metrics["macro_f1"],
		)
	except Exception as exc:  # noqa: BLE001
		error_text = traceback.format_exc()
		logger.error("任务失败: %s", exc)
		logger.error(error_text)
		summary.update({
			"status": "failed",
			"error": error_text,
			"duration_sec": float(time.time() - start_time),
			"end_time": now_string(),
		})
		append_error_log(output_root, task, error_text)
	finally:
		json_dump(run_dir / "run_summary.json", summary)

	return summary


# ============================================================================
# 七、主入口
# ============================================================================

def normalize_target_columns(targets):
	if isinstance(targets, str):
		print(f"警告: TARGET_COLUMNS 是字符串，已自动按单任务处理: {targets}")
		targets = (targets,)
	targets = tuple(dict.fromkeys(targets))
	if not targets:
		raise ValueError("TARGET_COLUMNS 不能为空")
	invalid = [task for task in targets if task not in ALL_TASKS]
	if invalid:
		raise ValueError(f"未知任务: {invalid}；可选: {ALL_TASKS}")
	return targets


def main():
	targets = normalize_target_columns(TARGET_COLUMNS)
	output_root = Path(CONFIG["output_root"])
	output_root.mkdir(parents=True, exist_ok=True)

	print("=" * 100)
	print(f"待训练任务: {', '.join(targets)}")
	print(f"数据目录: {Path(CONFIG['data_root']).resolve()}")
	print(f"输出目录: {output_root.resolve()}")
	print(f"模型文件: {Path(CONFIG['model_path']).resolve()}")
	print("=" * 100)

	results = []
	for task in targets:
		config = copy.deepcopy(CONFIG)
		try:
			result = train_task(task, config)
		except Exception as exc:  # noqa: BLE001
			error_text = traceback.format_exc()
			print(error_text)
			append_error_log(output_root, task, error_text)
			result = {
				"timestamp": now_string(),
				"target_column": task,
				"run_name": "",
				"run_dir": "",
				"status": "failed",
				"best_epoch": "",
				"best_model": "",
				"error": str(exc),
			}
			if not bool(CONFIG["continue_on_error"]):
				append_global_summary(output_root, result)
				raise
		append_global_summary(output_root, result)
		results.append(result)
		if result.get("status") == "failed" and not bool(CONFIG["continue_on_error"]):
			raise RuntimeError(f"任务 {task} 失败，已按 continue_on_error=False 停止")

	print("\n" + "=" * 100)
	print("全部任务结束")
	for result in results:
		status = result.get("status", "")
		task = result.get("target_column", "")
		best_epoch = result.get("best_epoch", "")
		test_metrics = result.get("test_metrics") or {}
		print(
			f"  {task}: status={status}, best_epoch={best_epoch}, "
			f"test_accuracy={test_metrics.get('accuracy', '')}, "
			f"test_macro_f1={test_metrics.get('macro_f1', '')}, "
			f"run_dir={result.get('run_dir', '')}"
		)
	print(f"汇总: {output_root / 'summary.csv'}")
	print(f"汇总 JSON: {output_root / 'summary.json'}")
	print("=" * 100)


if __name__ == "__main__":
	main()
