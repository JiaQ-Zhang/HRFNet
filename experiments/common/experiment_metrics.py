# -*- coding: utf-8 -*-
"""实验通用指标：从混淆矩阵计算 OA、AA、Kappa，并汇总 test_metrics.json。"""

import json
from pathlib import Path

import numpy as np


def kappa_from_confusion(confusion):
	confusion = np.asarray(confusion, dtype=np.float64)
	total = confusion.sum()
	if total <= 0:
		return 0.0
	observed = np.trace(confusion) / total
	expected = float(
		np.sum(confusion.sum(axis=1) * confusion.sum(axis=0)) / (total * total)
	)
	if expected >= 1.0:
		return 0.0
	return float((observed - expected) / (1.0 - expected))


def aa_from_confusion(confusion):
	confusion = np.asarray(confusion, dtype=np.float64)
	recalls = []
	for index in range(confusion.shape[0]):
		support = confusion[index, :].sum()
		if support > 0:
			recalls.append(confusion[index, index] / support)
	return float(np.mean(recalls)) if recalls else 0.0


def summarize_document(document):
	confusion = np.asarray(document["confusion_matrix"], dtype=np.int64)
	total = int(confusion.sum())
	correct = int(np.trace(confusion))
	oa = correct / total if total else 0.0
	return {
		"n": total,
		"classes": int(confusion.shape[0]),
		"oa": float(oa),
		"aa": aa_from_confusion(confusion),
		"kappa": kappa_from_confusion(confusion),
		"macro_precision": float(document.get("macro_precision", 0.0)),
		"macro_recall": float(document.get("macro_recall", 0.0)),
		"macro_f1": float(document.get("macro_f1", 0.0)),
		"weighted_f1": float(document.get("weighted_f1", 0.0)),
		"micro_f1": float(document.get("micro_f1", oa)),
		"loss": float(document.get("loss", 0.0)),
		"best_epoch": document.get("best_epoch", ""),
	}


def latest_run_with_test_metrics(task_dir):
	task_dir = Path(task_dir)
	if not task_dir.is_dir():
		return None
	candidates = [
		path
		for path in task_dir.iterdir()
		if path.is_dir() and (path / "test_metrics.json").is_file()
	]
	if not candidates:
		return None
	return max(candidates, key=lambda path: path.stat().st_mtime)


def load_test_metrics(run_dir):
	with (Path(run_dir) / "test_metrics.json").open("r", encoding="utf-8") as f:
		return json.load(f)
