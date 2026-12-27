# -*- coding: utf-8 -*-
"""按 H:\\外观.xlsx 的 6 项评分生成每片烟叶的原始位置和分类标签。

数据来源：
	- H:\\外观.xlsx：每片烟叶的颜色/成熟度/结构/身份/油分/色度分数。
	- F:\\YMH\\烟叶\\data\\副本评分表.xlsx：平均分到类别的区间规则。

标签规则：
	- 同一产地编号、同一等级的 3 片样本（-1/-2/-3）先按任务求平均，
	  再把组平均分结合“副本评分表”映射成一个标签，该标签同时赋给这 3 片样本。
	  例如 013-B-1/2/3 的颜色分为 7/6/7，组平均 6.6667，映射为“柠檬黄”。
	- 若同一样本在表中有多行（例如三位专家分成多行），先对同一样本求平均。
	- 色度缺失值按同组其它样本的平均分填充后再映射。
	- 身份任务同样按组平均，最终类别为 3 类（薄/稍厚/稍薄）。
	- 颜色类别“红棕”和油分标签“多”各只有 3 片，按稀有类别忽略：
	  这两个任务中对应标签留空，其它任务仍保留这些样本。
"""

import csv
import posixpath
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


PROJECT_DIR = Path(__file__).resolve().parent
LABEL_SOURCE_PATH = Path(r"H:\外观.xlsx")
RULES_PATH = PROJECT_DIR.parent / "烟叶" / "data" / "副本评分表.xlsx"
RAW_ROOT = Path(r"H:\上六片高光谱")
OUTPUT_PATH = PROJECT_DIR / "样本索引与标签.csv"
EXPECTED_SAMPLE_COUNT = 378

# 只有 3 片样本的稀有类别：对应任务的标签留空，不参与该任务。
IGNORED_CLASS_LABELS = {
	"颜色类别": ("红棕",),
	"油分标签": ("多",),
}
GENERIC_SOURCE_COLUMNS = {
	"颜色类别": "颜色标签来源",
	"身份标签": "身份标签来源",
	"油分标签": "油分标签来源",
}

NS = {
	"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
	"rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
	"pkg": "http://schemas.openxmlformats.org/package/2006/relationships",
}

SCORE_COLUMNS = ("颜色", "成熟度", "结构", "身份", "油分", "色度")
SCORE_DIMENSIONS = (
	("颜色", "颜色分数", "颜色组平均分", "颜色类别"),
	("成熟度", "成熟度分数", "成熟度组平均分", "成熟度标签"),
	("结构", "结构分数", "结构组平均分", "结构标签"),
	("身份", "身份分数", "身份组平均分", "身份标签"),
	("油分", "油分分数", "油分组平均分", "油分标签"),
	("色度", "色度分数", "色度组平均分", "色度标签"),
)
LABEL_COLUMNS = (
	"颜色类别",
	"成熟度标签",
	"结构标签",
	"身份标签",
	"油分标签",
	"色度标签",
)


def column_number(cell_reference):
	letters = re.match(r"[A-Z]+", cell_reference).group()
	number = 0
	for letter in letters:
		number = number * 26 + ord(letter) - ord("A") + 1
	return number


def read_xlsx_rows(path, sheet_index=0):
	with zipfile.ZipFile(path) as workbook:
		shared_strings = []
		if "xl/sharedStrings.xml" in workbook.namelist():
			shared_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
			shared_strings = [
				"".join(text.text or "" for text in item.iter(f"{{{NS['main']}}}t"))
				for item in shared_root.findall("main:si", NS)
			]

		workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
		relationships = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
		targets = {
			relationship.attrib["Id"]: relationship.attrib["Target"]
			for relationship in relationships.findall("pkg:Relationship", NS)
		}
		sheets = workbook_root.findall("main:sheets/main:sheet", NS)
		relationship_id = sheets[sheet_index].attrib[f"{{{NS['rel']}}}id"]
		target = targets[relationship_id]
		sheet_path = (
			target.lstrip("/")
			if target.startswith("/")
			else posixpath.normpath(posixpath.join("xl", target))
		)
		sheet_root = ET.fromstring(workbook.read(sheet_path))

		rows = []
		for row in sheet_root.findall(".//main:sheetData/main:row", NS):
			values = {}
			for cell in row.findall("main:c", NS):
				cell_type = cell.attrib.get("t")
				value_node = cell.find("main:v", NS)
				if cell_type == "inlineStr":
					value = "".join(
						text.text or ""
						for text in cell.iter(f"{{{NS['main']}}}t")
					)
				elif value_node is None:
					value = ""
				elif cell_type == "s":
					value = shared_strings[int(value_node.text)]
				else:
					value = value_node.text or ""
					if cell_type != "str":
						try:
							numeric = float(value)
							value = int(numeric) if numeric.is_integer() else numeric
						except ValueError:
							pass
				values[column_number(cell.attrib["r"])] = value
			rows.append(values)
		return rows


def rows_as_dicts(rows):
	headers = {column: str(value).strip() for column, value in rows[0].items()}
	return [
		{headers[column]: value for column, value in row.items() if headers.get(column)}
		for row in rows[1:]
	]


def read_score_rules(path):
	rows = read_xlsx_rows(path)
	headers = rows[0]
	rules = {}
	for label_column in range(1, max(headers) + 1, 2):
		dimension = str(headers.get(label_column, "")).strip()
		if not dimension:
			continue
		dimension_rules = []
		for row in rows[1:]:
			label = str(row.get(label_column, "")).strip()
			interval = str(row.get(label_column + 1, "")).strip()
			match = re.fullmatch(r"([0-9.]+)\s*<=\s*x\s*<\s*([0-9.]+)", interval)
			if label and match:
				dimension_rules.append((float(match.group(1)), float(match.group(2)), label))
		rules[dimension] = dimension_rules
	return rules


def score_label(score, rules):
	if score == "" or score is None:
		return ""
	for lower, upper, label in rules:
		if lower <= float(score) < upper:
			return label
	return ""


def format_score(score):
	if score == "" or score is None:
		return ""
	numeric = round(float(score), 4)
	return int(numeric) if numeric.is_integer() else numeric


def sample_id_from_filename(filename):
	sample_id = str(filename).strip()
	if sample_id.lower().endswith(".npy"):
		sample_id = sample_id[:-4]
	return sample_id


def average_expert_scores(rows):
	"""同一样本的多条评分记录按任务求平均；单行记录直接作为该样本的分数。"""
	grouped = {}
	order = []
	for row in rows:
		sample_id = sample_id_from_filename(row.get("文件名", ""))
		if not sample_id:
			raise ValueError("外观表存在缺少文件名的评分记录")
		bucket = grouped.get(sample_id)
		if bucket is None:
			bucket = {
				"样本ID": sample_id,
				"序号": row.get("序号", ""),
				"产地": str(row.get("产地", "")).strip(),
				"产地编号": sample_id.split("-", 1)[0],
				"等级": str(row.get("等级", "")).strip(),
				"values": {column: [] for column in SCORE_COLUMNS},
				"record_count": 0,
			}
			grouped[sample_id] = bucket
			order.append(sample_id)
		else:
			for key in ("序号", "产地", "等级"):
				if str(row.get(key, "")).strip() != str(bucket[key]).strip():
					raise ValueError(
						f"同一样本 {sample_id} 的{key}不一致: "
						f"{bucket[key]!r} != {row.get(key)!r}"
					)

		bucket["record_count"] += 1
		for column in SCORE_COLUMNS:
			value = row.get(column, "")
			if str(value).strip() != "":
				bucket["values"][column].append(float(value))

	samples = []
	for sample_id in order:
		bucket = grouped[sample_id]
		scores = {
			column: (sum(values) / len(values) if values else "")
			for column, values in bucket["values"].items()
		}
		samples.append({
			"样本ID": sample_id,
			"序号": bucket["序号"],
			"产地": bucket["产地"],
			"产地编号": bucket["产地编号"],
			"等级": bucket["等级"],
			"评分记录数": bucket["record_count"],
			"平均分": scores,
		})
	return samples


def group_samples(samples):
	"""按 产地编号 + 等级 分组；每组通常是 -1/-2/-3 三片样本。"""
	groups = {}
	order = []
	for sample in samples:
		key = (sample["产地编号"], sample["等级"])
		group = groups.get(key)
		if group is None:
			group = {
				"组ID": f"{sample['产地编号']}-{sample['等级']}",
				"产地": sample["产地"],
				"等级": sample["等级"],
				"members": [],
			}
			groups[key] = group
			order.append(key)
		elif group["产地"] != sample["产地"]:
			raise ValueError(
				f"组 {key} 的产地不一致: {group['产地']!r} != {sample['产地']!r}"
			)
		group["members"].append(sample)
	return groups, order


def group_average_scores(members):
	scores = {}
	for column in SCORE_COLUMNS:
		values = [member["平均分"][column] for member in members if member["平均分"][column] != ""]
		scores[column] = sum(values) / len(values) if values else ""
	return scores


def folder_candidates(sample_id):
	# 013-B 的专家表 ID 带 (zheng)，原始数据文件夹名不带。
	candidates = [sample_id]
	if "(zheng)" in sample_id:
		candidates.append(sample_id.replace("(zheng)", "", 1))
	return candidates


def locate_sample(sample_id):
	for folder_name in folder_candidates(sample_id):
		sample_dir = RAW_ROOT / folder_name
		if not sample_dir.is_dir():
			continue
		image_path = sample_dir / f"{sample_id}.png"
		hdr_candidates = (
			sample_dir / "capture" / f"REFLECTANCE_{sample_id}.hdr",
			sample_dir / "capture" / f"{sample_id}.hdr",
		)
		hdr_path = next((path for path in hdr_candidates if path.is_file()), None)
		return (
			folder_name,
			sample_dir,
			image_path if image_path.is_file() else None,
			hdr_path,
		)
	return None, None, None, None


def main():
	if not LABEL_SOURCE_PATH.is_file():
		raise FileNotFoundError(f"找不到标签文件: {LABEL_SOURCE_PATH}")
	if not RULES_PATH.is_file():
		raise FileNotFoundError(f"找不到评分规则表: {RULES_PATH}")

	score_rows = rows_as_dicts(read_xlsx_rows(LABEL_SOURCE_PATH))
	rules = read_score_rules(RULES_PATH)
	samples = average_expert_scores(score_rows)
	groups, group_order = group_samples(samples)

	if len(samples) != EXPECTED_SAMPLE_COUNT:
		raise ValueError(
			f"预期 {EXPECTED_SAMPLE_COUNT} 个样本，外观表实际读取 {len(samples)} 个"
		)
	missing_rules = sorted({dimension for dimension, _, _, _ in SCORE_DIMENSIONS} - set(rules))
	if missing_rules:
		raise ValueError(f"副本评分表缺少维度: {', '.join(missing_rules)}")

	group_info = {}
	for key in group_order:
		group = groups[key]
		members = group["members"]
		average_scores = group_average_scores(members)
		labels = {}
		for dimension, _, _, label_column in SCORE_DIMENSIONS:
			score = average_scores[dimension]
			label = score_label(score, rules.get(dimension, []))
			if str(score).strip() != "" and not label:
				raise ValueError(
					f"组 {group['组ID']} 的{dimension}平均分 {score} 未匹配任何评分区间"
				)
			labels[label_column] = label
		group_info[key] = {
			"average_scores": average_scores,
			"labels": labels,
		}

	output_rows = []
	missing_assets = []
	seen_sample_ids = set()

	for index, sample in enumerate(samples):
		sample_id = sample["样本ID"]
		if sample_id in seen_sample_ids:
			raise ValueError(f"外观表存在重复样本 ID: {sample_id}")
		seen_sample_ids.add(sample_id)

		key = (sample["产地编号"], sample["等级"])
		group = groups[key]
		info = group_info[key]
		average_scores = info["average_scores"]
		labels = info["labels"]

		folder_name, sample_dir, image_path, hdr_path = locate_sample(sample_id)
		if not sample_dir or not image_path or not hdr_path:
			missing_assets.append(
				f"{sample_id}(文件夹={sample_dir}, PNG={image_path}, HDR={hdr_path})"
			)

		row = {
			"索引": index,
			"序号": sample["序号"],
			"产地": sample["产地"],
			"产地编号": sample["产地编号"],
			"等级": sample["等级"],
			"样本ID": sample_id,
			"文件夹名": folder_name if folder_name else "",
			"组内样本ID": ",".join(member["样本ID"] for member in group["members"]),
			"组内样本数": len(group["members"]),
			"数据目录": str(sample_dir) if sample_dir else "",
			"PNG路径": str(image_path) if image_path else "",
			"HDR路径": str(hdr_path) if hdr_path else "",
		}

		for dimension, score_column, average_column, label_column in SCORE_DIMENSIONS:
			row[score_column] = format_score(sample["平均分"][dimension])
			row[average_column] = format_score(average_scores[dimension])
			label = labels[label_column]
			row[label_column] = label
			if label_column in GENERIC_SOURCE_COLUMNS:
				if label in IGNORED_CLASS_LABELS.get(label_column, ()):
					row[label_column] = ""
					row[GENERIC_SOURCE_COLUMNS[label_column]] = (
						f"{label}（{group['组ID']}组{len(group['members'])}片）已忽略"
					)
				else:
					row[GENERIC_SOURCE_COLUMNS[label_column]] = (
						"组平均分映射" if label else "未评分/未映射"
					)

		if sample["平均分"]["色度"] == "":
			row["色度估算分数"] = format_score(average_scores["色度"])
			row["色度估算参考样本"] = ",".join(
				member["样本ID"]
				for member in group["members"]
				if member["平均分"]["色度"] != ""
			)
			row["色度标签来源"] = "同产地同等级均值填充"
		else:
			row["色度估算分数"] = ""
			row["色度估算参考样本"] = ""
			row["色度标签来源"] = (
				"组平均分映射" if labels["色度标签"] else "未评分/未映射"
			)

		output_rows.append(row)

	if missing_assets:
		raise FileNotFoundError("以下样本的 PNG 或 HDR 未找到:\n" + "\n".join(missing_assets))

	fieldnames = list(output_rows[0])
	with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as output_file:
		writer = csv.DictWriter(output_file, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(output_rows)

	print(f"标签来源: {LABEL_SOURCE_PATH}")
	print(f"已生成: {OUTPUT_PATH}")
	print(f"样本数: {len(output_rows)}; PNG/HDR 缺失: 0")
	print(
		f"分组数: {len(groups)}; 组内样本数: "
		+ ", ".join(
			f"{size}片={count}组"
			for size, count in sorted(Counter(
				len(group["members"]) for group in groups.values()
			).items())
		)
	)
	print(f"色度缺失: {sum(row['色度标签来源'] == '同产地同等级均值填充' for row in output_rows)}; "
		f"已按同组均值填充")
	print(f"索引范围: 0-{len(output_rows) - 1}")
	print("文件夹名与样本 ID 不一致:")
	for row in output_rows:
		if row["文件夹名"] != row["样本ID"]:
			print(f"  {row['样本ID']} <- {row['文件夹名']}")

	print("\n6 个分类任务的标签分布（按样本数）:")
	for label_column in LABEL_COLUMNS:
		counts = Counter(row[label_column].strip() or "（空）" for row in output_rows)
		detail = ", ".join(
			f"{label}={count}"
			for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
		)
		print(f"  {label_column}: {detail}")

	print("\n忽略的稀有类别:")
	for key in group_order:
		group = groups[key]
		for label_column, ignored_labels in IGNORED_CLASS_LABELS.items():
			label = group_info[key]["labels"][label_column]
			if label in ignored_labels:
				print(
					f"  {label_column}={label}: 组 {group['组ID']}，"
					f"{len(group['members'])} 片，该任务标签已留空"
				)

	example_key = ("013", "B")
	if example_key in groups:
		group = groups[example_key]
		info = group_info[example_key]
		print("\n示例组 013-B:")
		for member in group["members"]:
			print(
				f"  {member['样本ID']} 颜色={format_score(member['平均分']['颜色'])}"
			)
		print(
			f"  组平均颜色={format_score(info['average_scores']['颜色'])} "
			f"-> {info['labels']['颜色类别']}"
		)


if __name__ == "__main__":
	main()
