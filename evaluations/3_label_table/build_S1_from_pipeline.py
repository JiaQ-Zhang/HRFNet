# -*- coding: utf-8 -*-
"""从 1数据处理.py 与 样本索引与标签.csv 整理修订版表 S1。

规则来源：1数据处理.py 实际使用的评分区间（副本评分表，不相交）。
标签来源：样本索引与标签.csv 的 6 个标签列 + 各"标签来源"列。
输出：表S1_修订评分区间.csv / .xlsx（Q3 目录 + 数据\1_标签与数据统计）
"""

import csv
import re
from collections import Counter
from pathlib import Path

import openpyxl

PROJECT_DIR = Path(__file__).resolve().parent
RULES_PATH = Path(r"F:\YMH\烟叶\data\副本评分表.xlsx")
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")

DIMENSIONS = (
	("颜色", "Color", "颜色类别", "颜色标签来源"),
	("成熟度", "Maturity", "成熟度标签", None),
	("结构", "Structure", "结构标签", None),
	("身份", "Leaf body", "身份标签", "身份标签来源"),
	("油分", "Oil grade", "油分标签", "油分标签来源"),
	("色度", "Chroma", "色度标签", "色度标签来源"),
)

ENGLISH = {
	"橘黄": "Orange Yellow", "柠檬黄": "Lemon Yellow", "红棕": "Reddish Brown",
	"微带青": "Slightly Greenish", "杂色": "Variegated", "青黄": "Greenish Yellow",
	"成熟": "Mature", "完熟": "Fully Ripe", "尚熟": "Nearly Ripe",
	"假熟": "Underripe", "欠熟": "Premature",
	"疏松": "Loose", "尚疏松": "Relatively Loose",
	"稍密": "Slightly Compact", "紧密": "Compact",
	"中等": "Medium", "稍薄": "Slightly Thin", "稍厚": "Slightly Thick",
	"薄": "Thin", "厚": "Thick",
	"多": "High", "有": "Moderate", "稍有": "Slight", "少": "Low",
	"浓": "High Saturation", "强": "Medium-High", "中": "Medium",
	"弱": "Medium-Low", "淡": "Low",
}


def read_rules():
	workbook = openpyxl.load_workbook(RULES_PATH, data_only=True)
	worksheet = workbook.active
	rows = list(worksheet.iter_rows(values_only=True))
	headers = rows[0]
	rules = {}
	for column in range(0, len(headers), 2):
		dimension = str(headers[column]).strip() if headers[column] else ""
		if not dimension:
			continue
		items = []
		for row in rows[1:]:
			label = str(row[column]).strip() if row[column] is not None else ""
			interval = (
				str(row[column + 1]).strip()
				if column + 1 < len(row) and row[column + 1] is not None
				else ""
			)
			match = re.fullmatch(r"([0-9.]+)\s*<=\s*x\s*<\s*([0-9.]+)", interval)
			if label and match:
				items.append((float(match.group(1)), float(match.group(2)), label))
		rules[dimension] = items
	return rules


def read_index():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	label_counts = {}
	excluded_notes = {}
	chroma_imputed = 0
	for row in rows:
		for _, _, label_column, source_column in DIMENSIONS:
			label = row.get(label_column, "").strip()
			if label:
				label_counts[(label_column, label)] = (
					label_counts.get((label_column, label), 0) + 1
				)
			if source_column:
				source = row.get(source_column, "").strip()
				if "已忽略" in source:
					excluded_notes.setdefault(label_column, Counter())[source] += 1
		if "同产地同等级均值填充" in row.get("色度标签来源", ""):
			chroma_imputed += 1
	return label_counts, excluded_notes, chroma_imputed


def main():
	rules = read_rules()
	label_counts, excluded_notes, chroma_imputed = read_index()

	rows = []
	for dimension, english_dim, label_column, _ in DIMENSIONS:
		for lower, upper, label in rules.get(dimension, []):
			count = label_counts.get((label_column, label), 0)
			notes = []
			if count == 0 and label_column == "颜色类别" and label == "红棕":
				notes.append("excluded (1 triplet)")
			elif count == 0 and label_column == "油分标签" and label == "多":
				notes.append("excluded (1 triplet)")
			elif count == 0:
				notes.append("0 leaves")
			if label_column == "色度标签":
				notes.append("48 leaves imputed by site-grade mean")
			rows.append({
				"Dimension": english_dim,
				"类别(中文)": label,
				"Class (English)": ENGLISH.get(label, label),
				"Score interval": f"[{lower:g}, {upper:g})",
				"Leaves in dataset": count,
				"Notes": "; ".join(notes),
			})

	fieldnames = (
		"Dimension", "类别(中文)", "Class (English)", "Score interval",
		"Leaves in dataset", "Notes",
	)
	with (PROJECT_DIR / "表S1_修订评分区间.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)

	workbook = openpyxl.Workbook()
	worksheet = workbook.active
	worksheet.title = "Table S1 (revised)"
	worksheet.append(list(fieldnames))
	for row in rows:
		worksheet.append([row.get(field, "") for field in fieldnames])
	xlsx_path = PROJECT_DIR / "表S1_修订评分区间.xlsx"
	try:
		workbook.save(xlsx_path)
	except PermissionError:
		xlsx_path = PROJECT_DIR / "表S1_修订评分区间_v2.xlsx"
		workbook.save(xlsx_path)

	print(f"已写入: {PROJECT_DIR / '表S1_修订评分区间.csv'}")
	print(f"已写入: {xlsx_path}")
	print(f"色度填充: {chroma_imputed} 叶")
	for row in rows:
		print(
			f"{row['Dimension']:10s} {row['Class (English)']:20s} "
			f"{row['Score interval']:12s} leaves={row['Leaves in dataset']:>3d} "
			f"{row['Notes']}"
		)


if __name__ == "__main__":
	main()
