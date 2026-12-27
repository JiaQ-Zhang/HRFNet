# -*- coding: utf-8 -*-
"""抽查相关曲面的峰是否尖锐（防止全零偏移是程序退化的假象）。只读。"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")

if os.name == "nt" and sys.prefix != sys.base_prefix:
	dll_dir = Path(sys.prefix) / "Library" / "bin"
	if dll_dir.is_dir():
		os.add_dll_directory(str(dll_dir))

from PIL import Image  # noqa: E402
from scipy.ndimage import sobel  # noqa: E402
from spectral import envi  # noqa: E402


def edge_map(image):
	image = np.asarray(image, dtype=np.float32)
	gx = sobel(image, axis=1)
	gy = sobel(image, axis=0)
	return np.sqrt(gx * gx + gy * gy)


def hdr_mean(image_path, shape):
	cube = envi.open(str(image_path)).open_memmap()
	indices = np.linspace(0, cube.shape[2] - 1, 8).astype(int)
	stack = np.empty((shape[0], shape[1], 8), dtype=np.float32)
	for i, band in enumerate(indices):
		stack[:, :, i] = np.asarray(cube[:, :, band], dtype=np.float32)
	return stack.mean(axis=2)


def main():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = {row["样本ID"]: row for row in csv.DictReader(f)}
	for sample_id in ("001-A-1", "013-B(zheng)-1", "048-C-3"):
		row = rows[sample_id]
		with Image.open(row["PNG路径"]) as image:
			gray = np.asarray(image.convert("L"), dtype=np.float32)
		hdr = hdr_mean(row["HDR路径"], gray.shape)
		e1 = edge_map(gray)
		e2 = edge_map(hdr)
		corr = np.fft.irfft2(
			np.fft.rfft2(e1) * np.fft.rfft2(e2).conj(), s=e1.shape
		)
		corr = np.fft.fftshift(corr)
		cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
		window = corr[cy - 4:cy + 5, cx - 4:cx + 5]
		window = window / window.max()
		print(sample_id, "edge能量(PNG,HDR):",
			round(float(e1.mean()), 2), round(float(e2.mean()), 2))
		print(np.round(window, 2))


if __name__ == "__main__":
	main()
