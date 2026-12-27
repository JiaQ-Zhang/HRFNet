# -*- coding: utf-8 -*-
"""独立汇总 5_消融实验3 的 5 次测试集任务级指标（均值 ± 标准差）并保存为 CSV。

读取：results/<A名>/油分标签/seed_42..46/test_metrics.json（原始文件，独立重算）
输出：消融实验任务级均值_独立重算.csv

口径：
  ACC    = 整体测试准确率 OA（test_metrics.json 的 accuracy）
  Kappa  = Cohen's kappa，由每个 seed 的混淆矩阵独立计算 kappa=(po-pe)/(1-pe)
  P/R/F1 = 宏平均（3 类不加权）
  std    = 5 个 seed 的样本标准差（statistics.stdev, ddof=1）
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "results"
TASK = "油分标签"
SEEDS = (42, 43, 44, 45, 46)

VARIANTS = (
    ("A0_HRFNet", "A0：完整 HRFNet"),
    ("A1_wo_MSC", "A1：w/o MultiScaleConv"),
    ("A2_wo_Res", "A2：w/o Residual"),
    ("A3_wo_CA", "A3：w/o ChannelAttention"),
    ("A4_wo_MSA", "A4：w/o Multi-Head Self-Attention"),
    ("A5_wo_Transformer", "A5：w/o Transformer"),
    ("A6_wo_Fusion", "A6：w/o 复杂 Fusion"),
    ("A7_HSI", "A7：仅 HSI 分支"),
    ("A8_RGB", "A8：仅 RGB 分支"),
)

METRICS = ("ACC", "Kappa", "macro_P", "macro_R", "macro_F1")
FIELDS = ["变体", "目录名", "runs"] + [
    f"{m}_{suffix}" for m in METRICS for suffix in ("mean", "std")
]

OUT_PATH = PROJECT_DIR / "消融实验任务级均值_独立重算.csv"
ACC_OUT_PATH = PROJECT_DIR / "消融实验任务级ACC.csv"


def mean_std(values):
    values = [float(v) for v in values]
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def cohen_kappa(cm):
    """由混淆矩阵计算 Cohen's kappa。cm 为 C×C 列表。"""
    n = sum(sum(row) for row in cm)
    po = sum(cm[i][i] for i in range(len(cm))) / n
    pe = sum(
        sum(row) * sum(cm[r][i] for r in range(len(cm)))
        for i, row in enumerate(cm)
    ) / (n * n)
    return (po - pe) / (1 - pe)


def collect():
    data = defaultdict(lambda: defaultdict(list))
    for vname, label in VARIANTS:
        for seed in SEEDS:
            path = RESULTS_ROOT / vname / TASK / f"seed_{seed}" / "test_metrics.json"
            if not path.is_file():
                print(f"跳过缺失: {path}")
                continue
            with path.open("r", encoding="utf-8") as f:
                d = json.load(f)
            data[vname]["ACC"].append(d["accuracy"])
            data[vname]["Kappa"].append(cohen_kappa(d["confusion_matrix"]))
            data[vname]["macro_P"].append(d["macro_precision"])
            data[vname]["macro_R"].append(d["macro_recall"])
            data[vname]["macro_F1"].append(d["macro_f1"])
    return data


def main():
    data = collect()
    rows = []
    for vname, label in VARIANTS:
        row = {"变体": label, "目录名": vname, "runs": len(data[vname]["ACC"])}
        for m in METRICS:
            mean, std = mean_std(data[vname][m])
            row[f"{m}_mean"] = round(mean, 6)
            row[f"{m}_std"] = round(std, 6)
        rows.append(row)

    def write_csv(path, rows_, fields_):
        try:
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields_)
                writer.writeheader()
                for row in rows_:
                    writer.writerow({k: row.get(k, "") for k in fields_})
            return path
        except PermissionError:
            # 文件被 Excel 等程序占用时，另存副本。
            alt = path.with_name(path.stem + "_新" + path.suffix)
            with alt.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields_)
                writer.writeheader()
                for row in rows_:
                    writer.writerow({k: row.get(k, "") for k in fields_})
            print(f"  ! {path} 被占用，已另存为: {alt}")
            return alt

    saved = write_csv(OUT_PATH, rows, FIELDS)
    print(f"已保存: {saved}")

    # 任务级 ACC（mean ± std）单独存一个 CSV
    acc_fields = ["变体", "目录名", "runs", "ACC_mean", "ACC_std"]
    acc_rows = [
        {
            "变体": row["变体"],
            "目录名": row["目录名"],
            "runs": row["runs"],
            "ACC_mean": row["ACC_mean"],
            "ACC_std": row["ACC_std"],
        }
        for row in rows
    ]
    saved_acc = write_csv(ACC_OUT_PATH, acc_rows, acc_fields)
    print(f"已保存: {saved_acc}")
    for row in rows:
        line = f"  {row['变体']}:"
        for m in METRICS:
            line += f" {m}={row[f'{m}_mean']*100:.2f}±{row[f'{m}_std']*100:.2f}"
        print(line)


if __name__ == "__main__":
    main()
