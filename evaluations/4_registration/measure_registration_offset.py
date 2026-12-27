# -*- coding: utf-8 -*-
"""Q5：PNG 与 HDR 残余配准偏移的实测（只读）。

方法：
	1. 读取每片叶的 PNG（转灰度）与 HDR（取 8 个均匀波段求均值，节省I/O）。
	2. 对两幅图各做 Sobel 边缘幅值图（叶片边界是强边缘）。
	3. 用 FFT 二维互相关求两张边缘图的峰值偏移 (dx, dy)，搜索范围 ±8 px。
	4. 输出每片叶的偏移与整体统计（均值、标准差、最大值、≤1px/≤2px 占比）。

只读：
	- F:\\YMH\\yanye_11_23\\样本索引与标签.csv
	- H:\\上六片高光谱\\<样本>\\<样本>.png 与 capture\\REFLECTANCE_<样本>.hdr

输出（写入本目录）：
	配准偏移明细.csv —— 每片叶的 dx/dy/偏移模长/图像尺寸
	配准偏移统计.csv —— 汇总统计
"""

import csv
import os
import statistics
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")
SEARCH_RANGE = 8  # ±8 px
NUM_HDR_BANDS = 8

if os.name == "nt" and sys.prefix != sys.base_prefix:
	dll_dir = Path(sys.prefix) / "Library" / "bin"
	if dll_dir.is_dir():
		os.add_dll_directory(str(dll_dir))

from PIL import Image  # noqa: E402
from scipy.ndimage import sobel  # noqa: E402
from spectral import envi  # noqa: E402


def edge_map(image):
	"""Sobel 边缘幅值图（3×3 sobel 的 x/y 分量平方和开方）。"""
	image = np.asarray(image, dtype=np.float32)
	gx = sobel(image, axis=1)
	gy = sobel(image, axis=0)
	return np.sqrt(gx * gx + gy * gy)


def cross_correlation_offset(map_a, map_b):
	"""FFT 互相关峰值偏移。返回 (dx, dy)：map_b 相对 map_a 的平移量（像素）。"""
	f_a = np.fft.rfft2(map_a)
	f_b = np.fft.rfft2(map_b)
	corr = np.fft.irfft2(f_a * f_b.conj(), s=map_a.shape)
	# 取中心附近 ±SEARCH_RANGE 的峰值，避免环绕歧义
	height, width = corr.shape
	corr = np.fft.fftshift(corr)
	cy, cx = height // 2, width // 2
	window = corr[
		cy - SEARCH_RANGE:cy + SEARCH_RANGE + 1,
		cx - SEARCH_RANGE:cx + SEARCH_RANGE + 1,
	]
	peak_y, peak_x = np.unravel_index(np.argmax(window), window.shape)
	dy = peak_y - SEARCH_RANGE
	dx = peak_x - SEARCH_RANGE
	return int(dx), int(dy)


def hdr_mean_bands(hdr_path, shape):
	"""读取 HDR 的 NUM_HDR_BANDS 个均匀波段并求均值（float32）。"""
	cube = envi.open(str(hdr_path)).open_memmap()
	bands = cube.shape[2]
	indices = np.linspace(0, bands - 1, NUM_HDR_BANDS).astype(int)
	stack = np.empty((shape[0], shape[1], len(indices)), dtype=np.float32)
	for i, band in enumerate(indices):
		stack[:, :, i] = np.asarray(cube[:, :, band], dtype=np.float32)
	return stack.mean(axis=2)


def main():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))

	detail_rows = []
	errors = []
	for row in rows:
		sample_id = row["样本ID"]
		png_path = Path(row["PNG路径"])
		hdr_path = Path(row["HDR路径"])
		try:
			with Image.open(png_path) as image:
				rgb = image.convert("L")
				png_gray = np.asarray(rgb, dtype=np.float32)
			height, width = png_gray.shape
			hdr_mean = hdr_mean_bands(hdr_path, (height, width))
			if hdr_mean.shape != png_gray.shape:
				raise ValueError(
					f"尺寸不一致: PNG {png_gray.shape}, HDR {hdr_mean.shape}"
				)
			png_edges = edge_map(png_gray)
			hdr_edges = edge_map(hdr_mean)
			dx, dy = cross_correlation_offset(png_edges, hdr_edges)
			magnitude = round(float(np.hypot(dx, dy)), 3)
			detail_rows.append({
				"样本ID": sample_id,
				"高": height,
				"宽": width,
				"dx_px": dx,
				"dy_px": dy,
				"偏移模长_px": magnitude,
			})
		except Exception as exc:  # noqa: BLE001
			errors.append((sample_id, str(exc)))

	detail_rows.sort(key=lambda r: r["样本ID"])
	with (PROJECT_DIR / "配准偏移明细.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(
			f,
			fieldnames=("样本ID", "高", "宽", "dx_px", "dy_px", "偏移模长_px"),
		)
		writer.writeheader()
		writer.writerows(detail_rows)

	dxs = [r["dx_px"] for r in detail_rows]
	dys = [r["dy_px"] for r in detail_rows]
	mags = [r["偏移模长_px"] for r in detail_rows]
	stats = {
		"样本数": len(detail_rows),
		"dx_均值_px": round(statistics.mean(dxs), 3),
		"dx_标准差_px": round(statistics.stdev(dxs), 3) if len(dxs) > 1 else 0,
		"dy_均值_px": round(statistics.mean(dys), 3),
		"dy_标准差_px": round(statistics.stdev(dys), 3) if len(dys) > 1 else 0,
		"偏移模长均值_px": round(statistics.mean(mags), 3),
		"偏移模长最大_px": round(max(mags), 3),
		"偏移≤1px占比": round(sum(1 for m in mags if m <= 1) / len(mags), 4),
		"偏移≤2px占比": round(sum(1 for m in mags if m <= 2) / len(mags), 4),
		"失败样本": len(errors),
	}
	with (PROJECT_DIR / "配准偏移统计.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.writer(f)
		writer.writerow(stats.keys())
		writer.writerow(stats.values())

	print("=== 配准偏移统计 ===")
	for key, value in stats.items():
		print(f"  {key}: {value}")
	if errors:
		print("失败样本:")
		for sample_id, message in errors:
			print(f"  {sample_id}: {message}")
	print(f"\n明细: {PROJECT_DIR / '配准偏移明细.csv'}")
	print(f"统计: {PROJECT_DIR / '配准偏移统计.csv'}")


if __name__ == "__main__":
	main()
