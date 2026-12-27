# -*- coding: utf-8 -*-
"""A0-A8 消融实验模型（第三轮：“直接移除”语义）。

A0：完整 HRFNet（与 model.py 结构一致）。
A1：直接移除多尺度卷积，不用其他卷积层替代；res1 首层输入改为 30 通道保证维度匹配。
A2：直接移除两个残差块，不用其他模块替代；为保证输出 256 维，把 MultiScaleConv
    输出通道调整为 256，两个通道注意力同步改为 256 通道（维度匹配的最小调整）。
A3：直接移除两个通道注意力模块。
A4：直接移除多头自注意力，保留 Transformer 的 LayerNorm + FFN + 残差；
    CLS token 在无注意力时不携带信息，因此 PNG 特征改用 patch token 均值池化
    （这是必要的相邻调整）。
A5：直接移除整个 Transformer 编码器；PNG 分支只用 PatchEmbedding + patch token
    均值池化 + 64→256 线性头，不引入任何卷积替代。
A6：直接移除多层融合网络，用单个 Linear(512, num_classes) 连接双分支特征。
A7：仅保留高光谱分支，直接移除 RGB 分支。
A8：仅保留 RGB 分支，直接移除高光谱分支。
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
			in_channels,
			out_channels,
			kernel_size=3,
			stride=stride,
			padding=1,
			bias=False,
		)
		self.bn1 = nn.BatchNorm2d(out_channels)
		self.relu = nn.ReLU(inplace=True)
		self.conv2 = nn.Conv2d(
			out_channels,
			out_channels,
			kernel_size=3,
			padding=1,
			bias=False,
		)
		self.bn2 = nn.BatchNorm2d(out_channels)
		if stride != 1 or in_channels != out_channels:
			self.shortcut = nn.Sequential(
				nn.Conv2d(
					in_channels,
					out_channels,
					kernel_size=1,
					stride=stride,
					bias=False,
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


class PatchEmbedding(nn.Module):
	def __init__(self, img_size=16, patch_size=4, in_channels=3, embed_dim=64):
		super().__init__()
		num_patches = (img_size // patch_size) ** 2
		self.proj = nn.Conv2d(
			in_channels,
			embed_dim,
			kernel_size=patch_size,
			stride=patch_size,
		)
		self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
		self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
		nn.init.trunc_normal_(self.cls_token, std=0.02)
		nn.init.trunc_normal_(self.pos_embed, std=0.02)

	def forward(self, x):
		batch = x.size(0)
		x = self.proj(x).flatten(2).transpose(1, 2)
		cls_tokens = self.cls_token.expand(batch, -1, -1)
		return torch.cat((cls_tokens, x), dim=1) + self.pos_embed


class TransformerEncoder(nn.Module):
	def __init__(self, embed_dim, num_heads=4, mlp_ratio=4.0, dropout=0.1):
		super().__init__()
		self.norm1 = nn.LayerNorm(embed_dim)
		self.attn = nn.MultiheadAttention(
			embed_dim,
			num_heads,
			dropout=dropout,
			batch_first=True,
		)
		self.norm2 = nn.LayerNorm(embed_dim)
		hidden = int(embed_dim * mlp_ratio)
		self.mlp = nn.Sequential(
			nn.Linear(embed_dim, hidden),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(hidden, embed_dim),
			nn.Dropout(dropout),
		)

	def forward(self, x):
		normalized = self.norm1(x)
		x = x + self.attn(normalized, normalized, normalized)[0]
		return x + self.mlp(self.norm2(x))


class TransformerEncoderNoMSA(nn.Module):
	"""A4：去掉多头自注意力，只保留 LayerNorm + FFN + 残差。"""

	def __init__(self, embed_dim, mlp_ratio=4.0, dropout=0.1):
		super().__init__()
		self.norm2 = nn.LayerNorm(embed_dim)
		hidden = int(embed_dim * mlp_ratio)
		self.mlp = nn.Sequential(
			nn.Linear(embed_dim, hidden),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(hidden, embed_dim),
			nn.Dropout(dropout),
		)

	def forward(self, x):
		return x + self.mlp(self.norm2(x))


class NpyBranch(nn.Module):
	"""A0/A3/A4/A6 等使用的完整 HDR 分支。"""

	def __init__(self, in_channels=30):
		super().__init__()
		self.multi_scale = MultiScaleConv(in_channels, out_channels=64)
		self.res1 = ResidualBlock(64, 128, stride=2)
		self.attn1 = ChannelAttention(128, reduction=8)
		self.res2 = ResidualBlock(128, 256, stride=2)
		self.attn2 = ChannelAttention(256, reduction=8)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.flatten = nn.Flatten()

	def forward(self, x):
		x = self.multi_scale(x)
		x = self.res1(x)
		x = self.attn1(x)
		x = self.res2(x)
		x = self.attn2(x)
		return self.flatten(self.pool(x))


class NpyBranchNoMSC(nn.Module):
	"""A1：无多尺度卷积，res1 直接接受 30 通道输入。"""

	def __init__(self, in_channels=30):
		super().__init__()
		self.res1 = ResidualBlock(in_channels, 128, stride=2)
		self.attn1 = ChannelAttention(128, reduction=8)
		self.res2 = ResidualBlock(128, 256, stride=2)
		self.attn2 = ChannelAttention(256, reduction=8)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.flatten = nn.Flatten()

	def forward(self, x):
		x = self.res1(x)
		x = self.attn1(x)
		x = self.res2(x)
		x = self.attn2(x)
		return self.flatten(self.pool(x))


class NpyBranchNoRes(nn.Module):
	"""A2：无残差块；MultiScaleConv 输出调到 256 维，两个注意力同步为 256 维。"""

	def __init__(self, in_channels=30):
		super().__init__()
		self.multi_scale = MultiScaleConv(in_channels, out_channels=256)
		self.attn1 = ChannelAttention(256, reduction=8)
		self.attn2 = ChannelAttention(256, reduction=8)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.flatten = nn.Flatten()

	def forward(self, x):
		x = self.multi_scale(x)
		x = self.attn1(x)
		x = self.attn2(x)
		return self.flatten(self.pool(x))


class NpyBranchNoCA(nn.Module):
	"""A3：无通道注意力，其余结构不变。"""

	def __init__(self, in_channels=30):
		super().__init__()
		self.multi_scale = MultiScaleConv(in_channels, out_channels=64)
		self.res1 = ResidualBlock(64, 128, stride=2)
		self.res2 = ResidualBlock(128, 256, stride=2)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.flatten = nn.Flatten()

	def forward(self, x):
		x = self.multi_scale(x)
		x = self.res1(x)
		x = self.res2(x)
		return self.flatten(self.pool(x))


class PngBranch(nn.Module):
	"""A0 等使用的完整 PNG 分支（ViT）。"""

	def __init__(self, embed_dim=64, num_heads=4, num_layers=3, dropout=0.1):
		super().__init__()
		self.patch_embed = PatchEmbedding(
			img_size=16,
			patch_size=4,
			in_channels=3,
			embed_dim=embed_dim,
		)
		self.encoder = nn.Sequential(*[
			TransformerEncoder(
				embed_dim,
				num_heads=num_heads,
				mlp_ratio=4.0,
				dropout=dropout,
			)
			for _ in range(num_layers)
		])
		self.png_head = nn.Sequential(
			nn.LayerNorm(embed_dim),
			nn.Linear(embed_dim, 256),
			nn.ReLU(inplace=True),
		)

	def forward(self, x):
		x = self.encoder(self.patch_embed(x))
		return self.png_head(x[:, 0])


class PngBranchNoMSA(nn.Module):
	"""A4：FFN-only Transformer；特征用 patch token 均值池化。"""

	def __init__(self, embed_dim=64, num_layers=3, dropout=0.1):
		super().__init__()
		self.patch_embed = PatchEmbedding(
			img_size=16,
			patch_size=4,
			in_channels=3,
			embed_dim=embed_dim,
		)
		self.encoder = nn.Sequential(*[
			TransformerEncoderNoMSA(
				embed_dim,
				mlp_ratio=4.0,
				dropout=dropout,
			)
			for _ in range(num_layers)
		])
		self.png_head = nn.Sequential(
			nn.LayerNorm(embed_dim),
			nn.Linear(embed_dim, 256),
			nn.ReLU(inplace=True),
		)

	def forward(self, x):
		tokens = self.encoder(self.patch_embed(x))
		return self.png_head(tokens[:, 1:, :].mean(dim=1))


class PngBranchNoTransformer(nn.Module):
	"""A5：无 Transformer 编码器；PatchEmbedding + patch 均值池化 + 线性头。"""

	def __init__(self, embed_dim=64):
		super().__init__()
		self.patch_embed = PatchEmbedding(
			img_size=16,
			patch_size=4,
			in_channels=3,
			embed_dim=embed_dim,
		)
		self.png_head = nn.Sequential(
			nn.LayerNorm(embed_dim),
			nn.Linear(embed_dim, 256),
			nn.ReLU(inplace=True),
		)

	def forward(self, x):
		tokens = self.patch_embed(x)
		return self.png_head(tokens[:, 1:, :].mean(dim=1))


class A0Model(nn.Module):
	"""A0：完整 HRFNet。"""

	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranch(in_channels=npy_in_channels)
		self.png_branch = PngBranch()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A1Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranchNoMSC(in_channels=npy_in_channels)
		self.png_branch = PngBranch()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A2Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranchNoRes(in_channels=npy_in_channels)
		self.png_branch = PngBranch()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A3Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranchNoCA(in_channels=npy_in_channels)
		self.png_branch = PngBranch()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A4Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranch(in_channels=npy_in_channels)
		self.png_branch = PngBranchNoMSA()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A5Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranch(in_channels=npy_in_channels)
		self.png_branch = PngBranchNoTransformer()
		self.fusion = nn.Sequential(
			nn.Linear(512, 1024),
			nn.BatchNorm1d(1024),
			nn.ReLU(inplace=True),
			nn.Dropout(0.6),
			nn.Linear(1024, 512),
			nn.BatchNorm1d(512),
			nn.ReLU(inplace=True),
			nn.Dropout(0.5),
			nn.Linear(512, 256),
			nn.BatchNorm1d(256),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(256, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A6Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranch(in_channels=npy_in_channels)
		self.png_branch = PngBranch()
		self.fusion = nn.Sequential(nn.Linear(512, num_classes))

	def forward(self, npy_input, png_input):
		return self.fusion(
			torch.cat(
				(
					self.npy_branch(npy_input),
					self.png_branch(png_input),
				),
				dim=1,
			)
		)


class A7Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.npy_branch = NpyBranch(in_channels=npy_in_channels)
		self.classifier = nn.Sequential(
			nn.Linear(256, 128),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(128, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.classifier(self.npy_branch(npy_input))


class A8Model(nn.Module):
	def __init__(self, num_classes=4, npy_in_channels=30):
		super().__init__()
		self.png_branch = PngBranch()
		self.classifier = nn.Sequential(
			nn.Linear(256, 128),
			nn.ReLU(inplace=True),
			nn.Dropout(0.4),
			nn.Linear(128, num_classes),
		)

	def forward(self, npy_input, png_input):
		return self.classifier(self.png_branch(png_input))
