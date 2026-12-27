# -*- coding: utf-8 -*-
"""绘制对比模型与本文模型的简要架构图，标注张量形状和数据流向。

输出：architecture/*.png 和 *.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "architecture"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
	"input": "#D9EAF7",
	"cnn": "#CFE2F3",
	"vit": "#D9EAD3",
	"fusion": "#FCE5CD",
	"head": "#EAD1DC",
	"class": "#FFF2CC",
}


def box(axis, x, y, width, height, text, color, fontsize=8):
	patch = FancyBboxPatch(
		(x, y),
		width,
		height,
		boxstyle="round,pad=0.03,rounding_size=0.08",
		linewidth=1.0,
		edgecolor="#444444",
		facecolor=color,
	)
	axis.add_patch(patch)
	axis.text(
		x + width / 2,
		y + height / 2,
		text,
		ha="center",
		va="center",
		fontsize=fontsize,
		wrap=True,
	)


def arrow(axis, start, end):
	axis.add_patch(
		FancyArrowPatch(
			start,
			end,
			arrowstyle="-|>",
			mutation_scale=10,
			linewidth=1.0,
			color="#333333",
		)
	)


def draw_branch(axis, x, blocks, color, title):
	axis.text(
		x + 1.35,
		6.85,
		title,
		ha="center",
		va="center",
		fontsize=11,
		fontweight="bold",
	)
	y = 5.95
	for index, block_text in enumerate(blocks):
		box(axis, x, y, 2.7, 0.75, block_text, color)
		if index < len(blocks) - 1:
			arrow(axis, (x + 1.35, y), (x + 1.35, y - 0.45))
		y -= 1.2
	return (x + 2.7, 5.95 - 1.2 * (len(blocks) - 1) + 0.375)


def draw_two_branch_model(
	title,
	left_title,
	left_blocks,
	right_title,
	right_blocks,
	fusion_blocks,
	filename,
):
	figure, axis = plt.subplots(figsize=(12.5, 7.0))
	axis.set_xlim(0, 12.5)
	axis.set_ylim(0, 7.2)
	axis.axis("off")
	axis.set_title(title, fontsize=14, fontweight="bold", pad=8)

	left_output = draw_branch(axis, 0.35, left_blocks, COLORS["cnn"], left_title)
	right_output = draw_branch(axis, 9.15, right_blocks, COLORS["vit"], right_title)

	center_x = 4.3
	width = 3.6
	y_positions = [4.55, 3.25, 1.95]
	for index, block_text in enumerate(fusion_blocks):
		color = COLORS["fusion"] if index < 2 else COLORS["class"]
		box(axis, center_x, y_positions[index], width, 0.8, block_text, color, fontsize=9)
		if index < len(fusion_blocks) - 1:
			arrow(
				axis,
				(center_x + width / 2, y_positions[index]),
				(center_x + width / 2, y_positions[index + 1] + 0.8),
			)

	arrow(axis, left_output, (center_x, y_positions[0] + 0.4))
	arrow(
		axis,
		(9.15, right_output[1]),
		(center_x + width, y_positions[0] + 0.4),
	)

	figure.tight_layout()
	figure.savefig(OUTPUT_DIR / f"{filename}.png", dpi=180)
	figure.savefig(OUTPUT_DIR / f"{filename}.pdf")
	plt.close(figure)


def draw_single_flow(title, blocks, filename):
	figure, axis = plt.subplots(figsize=(9, 7))
	axis.set_xlim(0, 9)
	axis.set_ylim(0, 7.2)
	axis.axis("off")
	axis.set_title(title, fontsize=14, fontweight="bold", pad=8)
	x = 2.0
	width = 5.0
	y = 5.9
	for index, (text, color) in enumerate(blocks):
		box(axis, x, y, width, 0.8, text, color, fontsize=9)
		if index < len(blocks) - 1:
			arrow(axis, (x + width / 2, y), (x + width / 2, y - 0.5))
		y -= 1.2
	figure.tight_layout()
	figure.savefig(OUTPUT_DIR / f"{filename}.png", dpi=180)
	figure.savefig(OUTPUT_DIR / f"{filename}.pdf")
	plt.close(figure)


def main():
	draw_two_branch_model(
		"Dual-ResNet18（双 CNN 融合）",
		"HDR 分支",
		["HDR 输入\n30×16×16", "ResNet18 conv1 30ch\n移除 MaxPool", "GAP + FC\n512 维特征"],
		"PNG 分支",
		["PNG 输入\n3×16×16", "ResNet18 conv1 3ch\n移除 MaxPool", "GAP + FC\n512 维特征"],
		["Concat\n1024 维", "FC 512\nReLU + Dropout", "num_classes\n分类 logits"],
		"dual_resnet18",
	)

	draw_two_branch_model(
		"Dual-CNN-ViT（CNN + Transformer 融合）",
		"HDR 分支",
		["HDR 输入\n30×16×16", "ResNet18 conv1 30ch\n移除 MaxPool", "GAP + FC\n512 维特征"],
		"PNG 分支",
		["PNG 输入\n3×16×16", "ViT Patch=4\nEmbed=64, 3 层, 4 头", "CLS Token\nFC 512"],
		["Concat\n1024 维", "MLP 分类头\n1024→512", "num_classes\n分类 logits"],
		"dual_cnn_vit",
	)

	draw_two_branch_model(
		"Dual-Cross-Attention（按 Concat 融合规格）",
		"HDR 分支",
		["HDR 输入\n30×16×16", "3 层 CNN\n30→64→128→256", "GAP + FC\n512 维特征"],
		"PNG 分支",
		["PNG 输入\n3×16×16", "3 层 CNN\n3→64→128→256", "GAP + FC\n512 维特征"],
		["Concat\n1024 维", "FC 512\nReLU + Dropout", "num_classes\n分类 logits"],
		"dual_cross_attention",
	)

	draw_single_flow(
		"RF / SVM（手工特征 + 传统分类器）",
		[
			("PNG 16×16×3\n768 维", COLORS["input"]),
			("HDR-PCA 16×16×30\n7680 维", COLORS["input"]),
			("Flatten + Concat\n8448 维", COLORS["fusion"]),
			("Random Forest / Linear SVM", COLORS["head"]),
			("num_classes 分类结果", COLORS["class"]),
		],
		"rf_svm",
	)

	draw_two_branch_model(
		"本文模型 HRFNet（多尺度 CNN + 通道注意力 + Transformer）",
		"HDR 分支",
		[
			"HDR-PCA 输入\n30×16×16",
			"MultiScaleConv\n1×1 / 3×3 / 5×5 → 64",
			"ResBlock 128\n+ ChannelAttention",
			"ResBlock 256\n+ ChannelAttention",
			"GAP\n256 维特征",
		],
		"PNG 分支",
		[
			"PNG 输入\n3×16×16",
			"PatchEmbedding\nPatch=4, Embed=64",
			"Transformer Encoder\n3 层, 4 头",
			"CLS Token\n256 维特征",
		],
		["Concat\n512 维", "FC 1024 → 512\nBN + ReLU + Dropout", "num_classes\n分类 logits"],
		"our_hrfnet",
	)

	print(f"架构图输出目录: {OUTPUT_DIR}")
	for path in sorted(OUTPUT_DIR.glob("*.png")):
		print(" ", path.name)


if __name__ == "__main__":
	main()
