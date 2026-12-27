# -*- coding: utf-8 -*-
"""Q2：产地分布表（每产地叶片数、等级、各任务标签分布）。只读。

输出：产地分布.csv（复制到 修改论文\数据\1_标签与数据统计\）
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")


def main():
	with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))

	sites = defaultdict(list)
	for row in rows:
		sites[(row["产地编号"], row["产地"])].append(row)

	site_rows = []
	for (site_id, site_name), leaves in sorted(sites.items()):
		grades = sorted({leaf["等级"] for leaf in leaves})
		row = {
			"产地编号": site_id,
			"产地": site_name,
			"叶片数": len(leaves),
			"等级": ",".join(grades),
		}
		for task in TASKS:
			counter = Counter(leaf[task] for leaf in leaves if leaf[task].strip())
			row[f"{task}_分布"] = ";".join(
				f"{label}={count}" for label, count in sorted(counter.items())
			)
		site_rows.append(row)

	fieldnames = ["产地编号", "产地", "叶片数", "等级", *[f"{t}_分布" for t in TASKS]]
	with (PROJECT_DIR / "产地分布.csv").open(
		"w", encoding="utf-8-sig", newline=""
	) as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(site_rows)

	leaf_counts = Counter(len(leaves) for leaves in sites.values())
	print(f"产地数: {len(sites)}; 每产地叶片数分布: {dict(leaf_counts)}")
	print(f"总叶片数: {sum(len(v) for v in sites.values())}")
	print(f"已写入: {PROJECT_DIR / '产地分布.csv'}")


if __name__ == "__main__":
	main()
