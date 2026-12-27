# -*- coding: utf-8 -*-
"""Q1：组级划分数据集构建（同(产地编号,等级)的3片叶整组同进一个集合）。

流程（每个任务）：
	1. 读 样本索引与标签.csv，按 (产地编号, 等级) 组成126个三元组；
	   该任务标签为空（被忽略的稀有组）的组不进入数据集。
	2. 组按类别 7:2:1 分层划分（seed=42），整组三片叶同属一个集合。
	3. 从 data_process/<任务>/{train,val,test} 既有数组按样本ID收集各组叶片
	   的全部patch，写入本目录 group_data/<任务>/<split>/。
	4. 在保留的30维子空间内，用组训练集patch的平均光谱重新拟合PCA基并旋转
	   全部patch（30→30是正交旋转，不改变保留信息；避免沿用旧划分拟合的基）。

输出目录：group_data/<任务>/（train/val/test + class_names 等元数据）
分组明细：group_split.csv
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(r"F:\YMH\yanye_11_23\样本索引与标签.csv")
DATA_ROOT = Path(r"F:\YMH\yanye_11_23\data_process")
OUTPUT_ROOT = PROJECT_DIR / "group_data"
TASKS = ("颜色类别", "成熟度标签", "结构标签", "身份标签", "油分标签", "色度标签")
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED = 42
CHUNK = 4096


def read_index():
    with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    group_meta = {}
    for row in rows:
        key = (row["产地编号"], row["等级"])
        groups[key].append(row["样本ID"])
        group_meta[key] = {
            "产地编号": row["产地编号"],
            "等级": row["等级"],
            "labels": {task: row[task].strip() for task in TASKS},
        }
    return groups, group_meta


def split_group_counts(count):
    if count < 3:
        return {"train": count, "val": 0, "test": 0}
    test_count = max(1, int(round(count * SPLIT_RATIOS["test"])))
    val_count = max(1, int(round(count * SPLIT_RATIOS["val"])))
    train_count = count - test_count - val_count
    return {"train": train_count, "val": val_count, "test": test_count}


def build_task(task, groups, group_meta):
    # 该任务下有效组（标签非空）
    valid_groups = {
        key: meta
        for key, meta in group_meta.items()
        if meta["labels"][task]
    }
    classes = sorted({meta["labels"][task] for meta in valid_groups.values()})
    class_index = {name: i for i, name in enumerate(classes)}

    rng = np.random.default_rng(SEED)
    group_split = {}
    split_groups = {name: [] for name in SPLITS}
    for class_name in classes:
        class_keys = [
            key for key, meta in valid_groups.items()
            if meta["labels"][task] == class_name
        ]
        rng.shuffle(class_keys)
        counts = split_group_counts(len(class_keys))
        offset = 0
        for split_name in SPLITS:
            selected = class_keys[offset:offset + counts[split_name]]
            offset += counts[split_name]
            split_groups[split_name].extend(selected)
            for key in selected:
                group_split[key] = split_name

    # 收集每个split需要的叶片
    leaves_by_split = {name: [] for name in SPLITS}
    for split_name in SPLITS:
        for key in split_groups[split_name]:
            leaves_by_split[split_name].extend(groups[key])

    # 源数据按样本ID建立索引
    source_index = {name: {} for name in SPLITS}
    source_arrays = {name: {} for name in SPLITS}
    for src_split in SPLITS:
        src_dir = DATA_ROOT / task / src_split
        sample_ids = np.load(src_dir / "sample_ids.npy")
        source_arrays[src_split]["sample_ids"] = sample_ids
        source_arrays[src_split]["png"] = np.load(
            src_dir / "png_patches.npy", mmap_mode="r"
        )
        source_arrays[src_split]["hdr"] = np.load(
            src_dir / "hdr_pca_patches.npy", mmap_mode="r"
        )
        source_arrays[src_split]["patch_xy"] = np.load(
            src_dir / "patch_xy.npy"
        )
        source_arrays[src_split]["patch_index"] = np.load(
            src_dir / "patch_index.npy"
        )
        for index, sample_id in enumerate(sample_ids):
            source_index[src_split].setdefault(str(sample_id), []).append(index)

    task_dir = OUTPUT_ROOT / task
    task_dir.mkdir(parents=True, exist_ok=True)
    np.save(task_dir / "class_names.npy", np.asarray(classes, dtype="<U32"))
    split_patch_counts = np.zeros((3, len(classes)), dtype=np.int64)
    class_leaf_counts = [0] * len(classes)

    for split_position, split_name in enumerate(SPLITS):
        leaves = leaves_by_split[split_name]
        # 计算该split总行数
        total = 0
        for leaf in leaves:
            for src_split in SPLITS:
                total += len(source_index[src_split].get(leaf, []))
        split_dir = task_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        png_out = np.lib.format.open_memmap(
            split_dir / "png_patches.npy", mode="w+",
            dtype=np.uint8, shape=(total, 16, 16, 3),
        )
        hdr_out = np.lib.format.open_memmap(
            split_dir / "hdr_pca_patches.npy", mode="w+",
            dtype=np.float32, shape=(total, 16, 16, 30),
        )
        xy_out = np.lib.format.open_memmap(
            split_dir / "patch_xy.npy", mode="w+",
            dtype=np.int32, shape=(total, 2),
        )
        idx_out = np.lib.format.open_memmap(
            split_dir / "patch_index.npy", mode="w+",
            dtype=np.int32, shape=(total,),
        )
        sid_out = np.lib.format.open_memmap(
            split_dir / "sample_ids.npy", mode="w+",
            dtype="<U32", shape=(total,),
        )
        label_out = np.lib.format.open_memmap(
            split_dir / "labels.npy", mode="w+",
            dtype=np.int64, shape=(total,),
        )
        write_position = 0
        for leaf in leaves:
            group_key = next(
                key for key in split_groups[split_name]
                if leaf in groups[key]
            )
            label = class_index[valid_groups[group_key]["labels"][task]]
            if split_name == "test":
                pass
            for src_split in SPLITS:
                indices = source_index[src_split].get(leaf, [])
                if not indices:
                    continue
                indices = np.asarray(indices, dtype=np.int64)
                end = write_position + len(indices)
                png_out[write_position:end] = np.asarray(
                    source_arrays[src_split]["png"][indices]
                )
                hdr_out[write_position:end] = np.asarray(
                    source_arrays[src_split]["hdr"][indices], dtype=np.float32
                )
                xy_out[write_position:end] = source_arrays[src_split]["patch_xy"][indices]
                idx_out[write_position:end] = source_arrays[src_split]["patch_index"][indices]
                sid_out[write_position:end] = leaf
                label_out[write_position:end] = label
                split_patch_counts[split_position, label] += len(indices)
                write_position = end
        png_out.flush(); hdr_out.flush(); xy_out.flush()
        idx_out.flush(); sid_out.flush(); label_out.flush()
        del png_out, hdr_out, xy_out, idx_out, sid_out, label_out
        print(f"{task} {split_name}: {total} patches", flush=True)

    # 各类叶片数
    for key in valid_groups:
        class_leaf_counts[
            class_index[valid_groups[key]["labels"][task]]
        ] += len(groups[key])
    np.save(
        task_dir / "class_leaf_counts.npy",
        np.asarray(class_leaf_counts, dtype=np.int64),
    )
    np.save(task_dir / "split_patch_counts.npy", split_patch_counts)

    # 组级PCA重拟合（30维子空间内，仅用组训练集）
    train_dir = task_dir / "train"
    train_hdr = np.load(train_dir / "hdr_pca_patches.npy", mmap_mode="r")
    mean_spectra = np.asarray(
        train_hdr[:], dtype=np.float32
    ).reshape(train_hdr.shape[0], -1, 30).mean(axis=1)
    pca = PCA(n_components=30, random_state=SEED)
    pca.fit(mean_spectra)
    np.save(task_dir / "pca_mean30.npy", pca.mean_.astype(np.float32))
    np.save(task_dir / "pca_components30.npy", pca.components_.astype(np.float32))
    del train_hdr, mean_spectra
    for split_name in SPLITS:
        path = task_dir / split_name / "hdr_pca_patches.npy"
        hdr = np.load(path, mmap_mode="r+")
        n = hdr.shape[0]
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            block = np.asarray(hdr[start:end], dtype=np.float32)
            pixels = block.reshape(-1, 30) - pca.mean_
            pixels = pixels @ pca.components_.T
            hdr[start:end] = pixels.reshape(end - start, 16, 16, 30)
        hdr.flush()
        del hdr
        print(f"{task} {split_name} PCA旋转完成", flush=True)

    return valid_groups, classes, group_split


def main():
    groups, group_meta = read_index()
    print(f"组数: {len(groups)}; 组内叶片数: {sorted({len(v) for v in groups.values()})}")
    split_rows = []
    for task in TASKS:
        print(f"\n===== {task} =====", flush=True)
        valid_groups, classes, group_split = build_task(task, groups, group_meta)
        for key in sorted(group_split):
            split_rows.append({
                "任务": task,
                "组ID": f"{key[0]}-{key[1]}",
                "类别": valid_groups[key]["labels"][task],
                "split": group_split[key],
                "叶片": ",".join(groups[key]),
            })
    with (PROJECT_DIR / "group_split.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=("任务", "组ID", "类别", "split", "叶片")
        )
        writer.writeheader()
        writer.writerows(split_rows)
    print(f"\n分组明细: {PROJECT_DIR / 'group_split.csv'}")
    print(f"数据目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
