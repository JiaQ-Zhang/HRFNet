# -*- coding: utf-8 -*-
"""Q10 简单融合对照模型：Early-Fusion CNN。

融合方式：在输入层把 HDR-PCA(30) 与 RGB(3) 按通道拼接为 33×16×16，
再送入单一分支（多尺度卷积 + 2个残差块 + 2个通道注意力 + GAP）与 MLP 分类头。
结构与 HRFNet 的 HSI 分支同构，参数量约 2.1M，与 HRFNet（2.56M）处于同一量级。
"""

import torch
import torch.nn as nn


class MultiScaleConv(nn.Module):
	def __init__(self, in_channels, out_channels):
		super().__init__()
		c1 = out_channels // 4
		c2 = out_channels // 4
		c3 = out_channels - c1 - c2
		self.branch1x1 = nn.Conv2d(in_channels, c1, kernel_size=1)
		self.branch3x3 = nn.Conv2d(in_channels, c2, kernel_size=3, padding=1)
		self.branch5x5 = nn.Conv2d(in_channels, c3, kernel_size=5, padding=2)
		self.bn = nn.BatchNorm2d(out_channels)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, x):
		out = torch.cat(
			(
				self.branch1x1(x),
				self.branch3x3(x),
				self.branch5x5(x),
			),
			dim=1,
		)
		return self.relu(self.bn(out))


class ResidualBlock(nn.Module):
	def __init__(self, in_channels, out_channels, stride=1):
		super().__init__()
		self.conv1 = nn.Conv2d(
			in_channels, out_channels, kernel_size=3,
			stride=stride, padding=1, bias=False,
		)
		self.bn1 = nn.BatchNorm2d(out_channels)
		self.relu = nn.ReLU(inplace=True)
		self.conv2 = nn.Conv2d(
			out_channels, out_channels, kernel_size=3, padding=1, bias=False,
		)
		self.bn2 = nn.BatchNorm2d(out_channels)
		if stride != 1 or in_channels != out_channels:
			self.shortcut = nn.Sequential(
				nn.Conv2d(
					in_channels, out_channels, kernel_size=1,
					stride=stride, bias=False,
				),
				nn.BatchNorm2d(out_channels),
			)
		else:
			self.shortcut = nn.Identity()

	def forward(self, x):
		out = self.relu(self.bn1(self.conv1(x)))
		out = self.bn2(self.conv2(out))
		out += self.shortcut(x)
		return self.relu(out)


class ChannelAttention(nn.Module):
	def __init__(self, in_channels, reduction=8):
		super().__init__()
		hidden = max(in_channels // reduction, 1)
		self.avg_pool = nn.AdaptiveAvgPool2d(1)
		self.mlp = nn.Sequential(
			nn.Linear(in_channels, hidden),
			nn.ReLU(inplace=True),
			nn.Linear(hidden, in_channels),
		)
		self.sigmoid = nn.Sigmoid()

	def forward(self, x):
		batch, channels, _, _ = x.size()
		weight = self.avg_pool(x).view(batch, channels)
		weight = self.mlp(weight).view(batch, channels, 1, 1)
		return x * self.sigmoid(weight)


class DualInputModel(nn.Module):
	"""Early fusion：输入通道级拼接，单分支提取，MLP 分类。"""

	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		in_channels = int(npy_in_channels) + 3  # 30 + RGB3 = 33
		self.multi_scale = MultiScaleConv(in_channels, out_channels=64)
		self.res1 = ResidualBlock(64, 128, stride=2)
		self.attn1 = ChannelAttention(128, reduction=8)
		self.res2 = ResidualBlock(128, 256, stride=2)
		self.attn2 = ChannelAttention(256, reduction=8)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.flatten = nn.Flatten()
		self.head = nn.Sequential(
			nn.Linear(256, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.3),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		x = torch.cat((npy_input, png_input), dim=1)
		x = self.multi_scale(x)
		x = self.res1(x)
		x = self.attn1(x)
		x = self.res2(x)
		x = self.attn2(x)
		return self.head(self.flatten(self.pool(x)))
