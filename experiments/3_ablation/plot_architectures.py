# -*- coding: utf-8 -*-
"""绘制 5_消融实验3 全部 9 个变体（A0–A8）的模型框架图。

依据 models/ablation_models.py 的真实结构绘制：
  A0 完整 HRFNet；A1 去多尺度卷积；A2 去残差块；A3 去通道注意力；
  A4 去多头自注意力（保留 LN+FFN）；A5 去整个 Transformer；A6 融合退化为单 Linear；
  A7 仅 HSI 分支；A8 仅 RGB 分支。
被移除/修改的模块用红色虚线框 + 灰色填充标出，标题附 5 seed 的 ACC±std 与 Kappa±std。

输出：模型框架图/ 下 9 张单图（A0_…png ~ A8_…png）+ 1 张 3×3 总览图。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "模型框架图"
OUT_DIR.mkdir(exist_ok=True)

C_HSI_F, C_HSI_E = "#DEEBF7", "#2E75B6"
C_RGB_F, C_RGB_E = "#E2F0D9", "#548235"
C_FUS_F, C_FUS_E = "#FBE5D6", "#C55A11"
C_OUT_F, C_OUT_E = "#E4DFEC", "#7030A0"
C_RM_F, C_RM_E = "#F2F2F2", "#C00000"
C_TXT = "#1F1F1F"

# 各变体指标（5 seed 均值±std，来自 消融实验任务级均值.csv）
VARIANTS = [
    dict(key="A0_full_HRFNet", label="A0 — Full HRFNet",
         acc="97.41±0.15", kap="0.9612±0.0022",
         msc="normal", res="normal", ca="normal",
         tf="full", head="cls", fusion="full", branches="both"),
    dict(key="A1_wo_MSC", label="A1 — w/o Multi-Scale Conv",
         acc="97.01±0.26", kap="0.9551±0.0039",
         msc="removed", res="normal", ca="normal",
         tf="full", head="cls", fusion="full", branches="both"),
    dict(key="A2_wo_Res", label="A2 — w/o Residual Blocks",
         acc="96.05±0.23", kap="0.9407±0.0034",
         msc="wide", res="removed", ca="normal",
         tf="full", head="cls", fusion="full", branches="both"),
    dict(key="A3_wo_CA", label="A3 — w/o Channel Attention",
         acc="97.26±0.16", kap="0.9590±0.0024",
         msc="normal", res="normal", ca="removed",
         tf="full", head="cls", fusion="full", branches="both"),
    dict(key="A4_wo_MSA", label="A4 — w/o Multi-Head Self-Attn.",
         acc="97.31±0.26", kap="0.9597±0.0038",
         msc="normal", res="normal", ca="normal",
         tf="nomsa", head="meanpool", fusion="full", branches="both"),
    dict(key="A5_wo_Transformer", label="A5 — w/o Transformer Encoder",
         acc="97.34±0.28", kap="0.9601±0.0042",
         msc="normal", res="normal", ca="normal",
         tf="removed", head="meanpool", fusion="full", branches="both"),
    dict(key="A6_wo_Fusion", label="A6 — w/o Complex Fusion",
         acc="97.31±0.15", kap="0.9597±0.0022",
         msc="normal", res="normal", ca="normal",
         tf="full", head="cls", fusion="linear", branches="both"),
    dict(key="A7_HSI_only", label="A7 — HSI Branch Only",
         acc="97.13±0.06", kap="0.9569±0.0009",
         msc="normal", res="normal", ca="normal",
         tf="full", head="cls", fusion="none", branches="hsi"),
    dict(key="A8_RGB_only", label="A8 — RGB Branch Only",
         acc="50.31±1.08", kap="0.2546±0.0164",
         msc="normal", res="normal", ca="normal",
         tf="full", head="cls", fusion="none", branches="rgb"),
]


def box(ax, x, y, w, h, text, face, edge, fs=9, ls="-", lw=1.6, txtcolor=C_TXT):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.6",
            linewidth=lw, linestyle=ls, edgecolor=edge,
            facecolor=face, zorder=3,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=txtcolor, zorder=4)


def removed_slot(ax, x, y, w, h, name, fs=9):
    box(ax, x, y, w, h, f"{name}\n(removed)", C_RM_F, C_RM_E,
        fs=fs - 0.5, ls=(0, (4, 2)), txtcolor="#808080")


def arrow(ax, p1, p2):
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(arrowstyle="-|>", color="#404040",
                        lw=1.4, shrinkA=1, shrinkB=1),
        zorder=2,
    )


def draw_panel(ax, v, fs=9):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    HX, HW = 3, 30      # HSI 列
    RX, RW = 67, 30     # RGB 列
    FX, FW = 38, 24     # Fusion 列
    HCX, RCX, FCX = HX + HW / 2, RX + RW / 2, FX + FW / 2

    # ---------- HSI 分支 ----------
    if v["branches"] in ("both", "hsi"):
        box(ax, HX, 84, HW, 8, "HSI input\n30 × 16 × 16", C_HSI_F, C_HSI_E, fs)
        prev = (HCX, 84)
        # multi-scale conv
        if v["msc"] == "normal":
            box(ax, HX, 69, HW, 10, "Multi-Scale Conv\n1×1 / 3×3 / 5×5 → 64ch",
                C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 79))
            prev = (HCX, 69)
        elif v["msc"] == "wide":  # A2：输出调为 256 通道
            box(ax, HX, 69, HW, 10, "Multi-Scale Conv\n1×1 / 3×3 / 5×5 → 256ch",
                C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 79))
            prev = (HCX, 69)
        else:  # removed
            removed_slot(ax, HX, 69, HW, 10, "Multi-Scale Conv", fs)
            prev = (HCX, 79)
        # res1
        if v["res"] == "normal":
            text = ("Residual Block\n30→128, stride 2" if v["msc"] == "removed"
                    else "Residual Block\n64→128, stride 2")
            box(ax, HX, 56, HW, 8, text, C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 64))
            prev = (HCX, 56)
        else:
            removed_slot(ax, HX, 56, HW, 8, "Residual Block", fs)
            prev = (HCX, 64)
        # ca1
        ch = "256ch" if v["res"] == "removed" else "128ch"
        if v["ca"] == "normal":
            box(ax, HX, 45, HW, 6, f"Channel Attention\n{ch}", C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 51))
            prev = (HCX, 45)
        else:
            removed_slot(ax, HX, 45, HW, 6, "Channel Attention", fs)
            prev = (HCX, 51)
        # res2
        if v["res"] == "normal":
            box(ax, HX, 32, HW, 8, "Residual Block\n128→256, stride 2",
                C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 40))
            prev = (HCX, 32)
        else:
            removed_slot(ax, HX, 32, HW, 8, "Residual Block", fs)
            prev = (HCX, 40)
        # ca2
        if v["ca"] == "normal":
            box(ax, HX, 21, HW, 6, "Channel Attention\n256ch", C_HSI_F, C_HSI_E, fs)
            arrow(ax, prev, (HCX, 27))
            prev = (HCX, 21)
        else:
            removed_slot(ax, HX, 21, HW, 6, "Channel Attention", fs)
            prev = (HCX, 27)
        box(ax, HX, 8, HW, 8, "GAP → Flatten\n256-d", C_HSI_F, C_HSI_E, fs)
        arrow(ax, prev, (HCX, 16))
        hsi_out = (HX + HW, 12)   # 右边缘出点
    else:
        removed_slot(ax, HX, 20, HW, 64, "HSI branch", fs + 2)
        hsi_out = None

    # ---------- RGB 分支 ----------
    if v["branches"] in ("both", "rgb"):
        box(ax, RX, 84, RW, 8, "RGB input\n3 × 16 × 16", C_RGB_F, C_RGB_E, fs)
        prev = (RCX, 84)
        box(ax, RX, 69, RW, 10, "Patch Embedding\n4×4 → 17 tokens (64-d)",
            C_RGB_F, C_RGB_E, fs)
        arrow(ax, prev, (RCX, 79))
        prev = (RCX, 69)
        if v["tf"] == "full":
            box(ax, RX, 44, RW, 20, "Transformer Encoder ×3\nLN → MHSA (4 heads) → +\nLN → MLP (256) → +",
                C_RGB_F, C_RGB_E, fs)
            arrow(ax, prev, (RCX, 64))
            prev = (RCX, 44)
        elif v["tf"] == "nomsa":  # A4：保留 LN+FFN，去掉注意力
            box(ax, RX, 44, RW, 20, "Transformer ×3 (w/o MSA)\nLN → MLP (256) → +\n[MHSA removed]",
                C_RGB_F, C_RGB_E, fs, ls=(0, (4, 2)))
            arrow(ax, prev, (RCX, 64))
            prev = (RCX, 44)
        else:  # removed
            removed_slot(ax, RX, 44, RW, 20, "Transformer Encoder", fs)
            prev = (RCX, 64)
        if v["head"] == "cls":
            box(ax, RX, 21, RW, 8, "CLS token\nLN → Linear 64→256", C_RGB_F, C_RGB_E, fs)
        else:  # A4/A5：patch token 均值池化
            box(ax, RX, 21, RW, 8, "Patch Mean-Pool\nLN → Linear 64→256",
                C_RGB_F, C_RGB_E, fs, ls=(0, (4, 2)))
        arrow(ax, prev, (RCX, 29))
        box(ax, RX, 10, RW, 5, "256-d", C_RGB_F, C_RGB_E, fs - 1)
        arrow(ax, (RCX, 21), (RCX, 15))
        rgb_out = (RX, 12.5)   # 左边缘出点
    else:
        removed_slot(ax, RX, 20, RW, 64, "RGB branch", fs + 2)
        rgb_out = None

    # ---------- Fusion / Classifier ----------
    if v["fusion"] == "full":
        box(ax, FX, 50, FW, 7, "Concat\n512-d", C_FUS_F, C_FUS_E, fs)
        prev = (FCX, 50)
        box(ax, FX, 40, FW, 7, "FC 512→1024\nBN + ReLU + Drop 0.6",
            C_FUS_F, C_FUS_E, fs)
        arrow(ax, prev, (FCX, 47))
        prev = (FCX, 40)
        box(ax, FX, 30, FW, 7, "FC 1024→512\nBN + ReLU + Drop 0.5",
            C_FUS_F, C_FUS_E, fs)
        arrow(ax, prev, (FCX, 37))
        prev = (FCX, 30)
        box(ax, FX, 20, FW, 7, "FC 512→256\nBN + ReLU + Drop 0.4",
            C_FUS_F, C_FUS_E, fs)
        arrow(ax, prev, (FCX, 27))
        prev = (FCX, 20)
        out_text = "FC 256→3\n(Low / Moderate / Slight)"
    elif v["fusion"] == "linear":  # A6
        box(ax, FX, 50, FW, 7, "Concat\n512-d", C_FUS_F, C_FUS_E, fs)
        prev = (FCX, 50)
        box(ax, FX, 20, FW, 24, "Linear 512→3\n(simple fusion)",
            C_FUS_F, C_FUS_E, fs)
        arrow(ax, prev, (FCX, 44))
        prev = (FCX, 20)
        out_text = "3 classes\n(Low / Moderate / Slight)"
    else:  # A7/A8：单分支 + 独立分类头
        box(ax, FX, 34, FW, 12, "Classifier\nFC 256→128 → ReLU → Drop 0.4\nFC 128→3",
            C_FUS_F, C_FUS_E, fs)
        prev = (FCX, 34)
        out_text = "3 classes\n(Low / Moderate / Slight)"
    box(ax, FX, 8, FW, 7, out_text, C_OUT_F, C_OUT_E, fs)
    arrow(ax, prev, (FCX, 15))

    # 分支 → 融合 连线
    if v["fusion"] == "full":
        if hsi_out is not None:
            arrow(ax, hsi_out, (FX, 53.5))
        if rgb_out is not None:
            arrow(ax, rgb_out, (FX + FW, 53.5))
    elif v["fusion"] == "linear":
        if hsi_out is not None:
            arrow(ax, hsi_out, (FX, 53.5))
        if rgb_out is not None:
            arrow(ax, rgb_out, (FX + FW, 53.5))
    else:
        if v["branches"] == "hsi" and hsi_out is not None:
            arrow(ax, hsi_out, (FX, 40))
        if v["branches"] == "rgb" and rgb_out is not None:
            arrow(ax, rgb_out, (FX + FW, 40))

    ax.set_title(
        f"{v['label']}    ACC {v['acc']}%    κ {v['kap']}",
        fontsize=fs + 2, color="#1F1F1F", pad=6,
    )


def main():
    # ---- 9 张单图 ----
    for v in VARIANTS:
        fig, ax = plt.subplots(figsize=(11, 6.8))
        draw_panel(ax, v, fs=9.5)
        fig.tight_layout()
        path = OUT_DIR / f"{v['key']}.png"
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        print("saved:", path.name)

    # ---- 3×3 总览图 ----
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for ax, v in zip(axes.flat, VARIANTS):
        draw_panel(ax, v, fs=7.2)
        ax.set_title(
            f"{v['label']}    ACC {v['acc']}%    κ {v['kap']}",
            fontsize=9, color="#1F1F1F", pad=4,
        )
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=C_HSI_F, edgecolor=C_HSI_E, label="HSI branch"),
        Patch(facecolor=C_RGB_F, edgecolor=C_RGB_E, label="RGB branch"),
        Patch(facecolor=C_FUS_F, edgecolor=C_FUS_E, label="Fusion / classifier"),
        Patch(facecolor=C_RM_F, edgecolor=C_RM_E, linestyle=(0, (4, 2)),
              label="Removed module"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(
        "Ablation architectures A0–A8 (5-seed test-set ACC and Cohen's κ, mean ± std)",
        fontsize=15, y=1.0,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.985))
    path = OUT_DIR / "消融模型框架图_总览.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("saved:", path.name)


if __name__ == "__main__":
    main()
