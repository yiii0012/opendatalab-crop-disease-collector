# -*- coding: utf-8 -*-
"""多任务分类模型：共享 CNN backbone + 三个任务头。

    输入图片
      -> MobileNetV3-Small 共享特征
      -> 作物种类头   (n_crops，默认 12 类)
      -> 健康状态头   (n_health，2 类：病害 / 健康)
      -> 具体病害头   (n_full，默认 25 类，如 Apple rust / Tomato late blight)

训练时三个头的交叉熵损失加权求和；推理时以“具体病害头”为细粒度结论，
作物头与健康头作为辅助判断，三者也可做一致性校验。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class MultiTaskCropModel(nn.Module):
    def __init__(self, n_crops: int = 12, n_health: int = 2, n_full: int = 25,
                 pretrained: bool = True, dropout: float = 0.2):
        super().__init__()

        weights = None
        if pretrained:
            try:
                weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            except Exception:
                weights = None
        try:
            backbone = models.mobilenet_v3_small(weights=weights)
        except Exception as e:  # 无网络导致预训练权重下载失败时，退回随机初始化
            print(f"[警告] 加载 ImageNet 预训练权重失败（{e}），改用随机初始化。")
            backbone = models.mobilenet_v3_small(weights=None)

        # classifier[0] 是 Linear(576 -> 1024)，其 in_features 即卷积输出维度
        feat_dim = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.feat_dim = feat_dim

        def head(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(256, out_dim),
            )

        self.crop_head = head(n_crops)
        self.health_head = head(n_health)
        self.full_head = head(n_full)

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        return {
            "crop": self.crop_head(feat),
            "health": self.health_head(feat),
            "full": self.full_head(feat),
        }

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True
