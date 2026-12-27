# -*- coding: utf-8 -*-
"""对比实验：RF / SVM（手工特征）。

输入特征：PNG 16×16×3（768 维）+ HDR-PCA 16×16×30（7680 维）
          拼接/展平为 8448 维 = 16×16×33。
在油分标签任务上各训练一次，保存测试指标、逐类指标、混淆矩阵与预测结果。
"""

import csv
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier

PROJECT_DIR = Path(__file__).resolve().parent
COMMON_DIR = PROJECT_DIR.parent / "common"
if str(COMMON_DIR) not in sys.path:
	sys.path.insert(0, str(COMMON_DIR))
import training_module  # noqa: E402


DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
TASK = "油分标签"
TASK_DIR = DATA_ROOT / TASK
OUTPUT_ROOT = PROJECT_DIR / "results" / TASK
FEATURE_DIM = 16 * 16 * 3 + 16 * 16 * 30


def json_dump(path, obj):
	with Path(path).open("w", encoding="utf-8") as output_file:
		json.dump(obj, output_file, ensure_ascii=False, indent=2, default=str)


def load_features(split, chunk_size=1024):
	split_dir = TASK_DIR / split
	png = np.load(split_dir / "png_patches.npy", mmap_mode="r")
	hdr = np.load(split_dir / "hdr_pca_patches.npy", mmap_mode="r")
	labels = np.load(split_dir / "labels.npy")
	sample_ids = np.load(split_dir / "sample_ids.npy")
	patch_xy = np.load(split_dir / "patch_xy.npy")
	patch_index = np.load(split_dir / "patch_index.npy")
	n = len(labels)
	features = np.empty((n, FEATURE_DIM), dtype=np.float32)
	for start in range(0, n, chunk_size):
		end = min(start + chunk_size, n)
		png_chunk = np.asarray(png[start:end], dtype=np.float32) / 255.0
		hdr_chunk = np.asarray(hdr[start:end], dtype=np.float32)
		minimum = hdr_chunk.min(axis=(1, 2, 3), keepdims=True)
		maximum = hdr_chunk.max(axis=(1, 2, 3), keepdims=True)
		hdr_chunk = (hdr_chunk - minimum) / np.maximum(maximum - minimum, 1e-6)
		features[start:end, : 16 * 16 * 3] = png_chunk.reshape(end - start, -1)
		features[start:end, 16 * 16 * 3:] = hdr_chunk.reshape(end - start, -1)
	return {
		"features": features,
		"labels": labels,
		"sample_ids": sample_ids,
		"patch_xy": patch_xy,
		"patch_index": patch_index,
	}


def softmax(scores):
	scores = np.asarray(scores, dtype=np.float64)
	scores = scores - scores.max(axis=1, keepdims=True)
	exp = np.exp(scores)
	return exp / exp.sum(axis=1, keepdims=True)


def save_predictions(path, data, targets, predictions, probabilities, class_names):
	confidence = probabilities.max(axis=1)
	fieldnames = (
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
	with Path(path).open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		for index in range(len(targets)):
			x0, y0 = data["patch_xy"][index]
			true_index = int(targets[index])
			predicted_index = int(predictions[index])
			row = {
				"sample_id": str(data["sample_ids"][index]),
				"patch_index": int(data["patch_index"][index]),
				"x": int(x0),
				"y": int(y0),
				"true_index": true_index,
				"true_label": class_names[true_index],
				"predicted_index": predicted_index,
				"predicted_label": class_names[predicted_index],
				"confidence": float(confidence[index]),
				"correct": int(true_index == predicted_index),
			}
			for class_index, class_name in enumerate(class_names):
				row[f"prob_{class_name}"] = float(probabilities[index, class_index])
			writer.writerow(row)


def evaluate_and_save(name, model, train_data, val_data, test_data, class_names, config):
	run_dir = OUTPUT_ROOT / name
	run_dir.mkdir(parents=True, exist_ok=True)
	start_time = time.time()

	val_predictions = model.predict(val_data["features"])
	test_predictions = model.predict(test_data["features"])
	if hasattr(model, "predict_proba"):
		val_probabilities = model.predict_proba(val_data["features"])
		test_probabilities = model.predict_proba(test_data["features"])
	else:
		val_probabilities = softmax(model.decision_function(val_data["features"]))
		test_probabilities = softmax(model.decision_function(test_data["features"]))

	val_metrics = training_module.compute_metrics(
		val_data["labels"], val_predictions, class_names
	)
	test_metrics = training_module.compute_metrics(
		test_data["labels"], test_predictions, class_names
	)
	val_metrics["loss"] = 0.0
	test_metrics["loss"] = 0.0
	val_document = {
		"target_column": TASK,
		"model": name,
		"class_names": class_names,
		**val_metrics,
	}
	test_document = {
		"target_column": TASK,
		"model": name,
		"class_names": class_names,
		**test_metrics,
	}
	json_dump(run_dir / "val_metrics.json", val_document)
	json_dump(run_dir / "test_metrics.json", test_document)
	training_module.save_per_class_csv(
		run_dir / "test_per_class.csv", test_metrics["per_class"]
	)
	training_module.save_confusion_csv(
		run_dir / "test_confusion_matrix.csv",
		class_names,
		test_metrics["confusion_matrix"],
	)
	save_predictions(
		run_dir / "val_predictions.csv",
		val_data,
		val_data["labels"],
		val_predictions,
		val_probabilities,
		class_names,
	)
	save_predictions(
		run_dir / "test_predictions.csv",
		test_data,
		test_data["labels"],
		test_predictions,
		test_probabilities,
		class_names,
	)
	joblib.dump(model, run_dir / "model.joblib")
	json_dump(run_dir / "config.json", {
		"model": name,
		"task": TASK,
		"feature_dim": FEATURE_DIM,
		"train_samples": len(train_data["labels"]),
		"val_samples": len(val_data["labels"]),
		"test_samples": len(test_data["labels"]),
		"class_names": class_names,
		"config": config,
		"duration_sec": time.time() - start_time,
	})
	print(
		f"{name}: test accuracy={test_metrics['accuracy']:.4f}, "
		f"macro_f1={test_metrics['macro_f1']:.4f} -> {run_dir}"
	)
	return run_dir


def run():
	class_names = [
		str(value) for value in np.load(TASK_DIR / "class_names.npy").tolist()
	]
	print(f"加载特征: {TASK}，特征维度 {FEATURE_DIM}")
	train_data = load_features("train")
	val_data = load_features("val")
	test_data = load_features("test")
	print(
		f"train/val/test: {len(train_data['labels'])}/"
		f"{len(val_data['labels'])}/{len(test_data['labels'])}"
	)

	random_forest_path = OUTPUT_ROOT / "RandomForest" / "test_metrics.json"
	if random_forest_path.is_file():
		print("RandomForest 已完成，跳过重复训练")
	else:
		random_forest = RandomForestClassifier(
			n_estimators=300,
			max_features="sqrt",
			n_jobs=-1,
			random_state=42,
			verbose=1,
		)
		print("训练 RandomForest ...")
		random_forest.fit(train_data["features"], train_data["labels"])
		evaluate_and_save(
			"RandomForest",
			random_forest,
			train_data,
			val_data,
			test_data,
			class_names,
			{"n_estimators": 300, "max_features": "sqrt", "random_state": 42},
		)

	# 线性 SVM，用 SGD hinge 求解，避免 LinearSVC 在 42k×8448 上收敛过慢。
	svm = SGDClassifier(
		loss="hinge",
		penalty="l2",
		alpha=1e-4,
		max_iter=100,
		tol=1e-3,
		average=True,
		random_state=42,
		n_jobs=-1,
		verbose=1,
	)
	print("训练 LinearSVM（SGD hinge）...")
	svm.fit(train_data["features"], train_data["labels"])
	evaluate_and_save(
		"LinearSVM",
		svm,
		train_data,
		val_data,
		test_data,
		class_names,
		{
			"loss": "hinge",
			"alpha": 1e-4,
			"max_iter": 100,
			"average": True,
			"linear_svm_solver": "SGD",
			"random_state": 42,
		},
	)


if __name__ == "__main__":
	run()
