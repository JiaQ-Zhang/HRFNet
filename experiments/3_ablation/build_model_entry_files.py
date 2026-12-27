# -*- coding: utf-8 -*-
"""生成 models 下的 A0-A8 入口文件（统一提供 DualInputModel）。"""
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

MAPPING = {
	"A0_HRFNet": "A0Model",
	"A1_wo_MSC": "A1Model",
	"A2_wo_Res": "A2Model",
	"A3_wo_CA": "A3Model",
	"A4_wo_MSA": "A4Model",
	"A5_wo_Transformer": "A5Model",
	"A6_wo_Fusion": "A6Model",
	"A7_HSI": "A7Model",
	"A8_RGB": "A8Model",
}

for filename, class_name in MAPPING.items():
	path = MODELS_DIR / f"{filename}.py"
	path.write_text(
		"# -*- coding: utf-8 -*-\n"
		f"from ablation_models import {class_name} as DualInputModel\n",
		encoding="utf-8",
	)
	print(path)
