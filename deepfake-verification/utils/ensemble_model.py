import torch
import torch.nn as nn
from torchvision import models


class EnsembleModel(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.5, freeze_first_n=20):
        super().__init__()

        # -------- Vision Transformer --------
        self.vit = models.vit_b_16(
            weights=models.ViT_B_16_Weights.IMAGENET1K_V1
        )
        vit_in = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Identity()

        # -------- EfficientNet --------
        self.efficientnet = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        eff_in = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Identity()

        # -------- ResNet --------
        self.resnet = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1
        )
        res_in = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        # -------- Classifier --------
        combined_features = vit_in + eff_in + res_in

        self.classifier = nn.Sequential(
            nn.Linear(combined_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        vit_out = self.vit(x)
        eff_out = self.efficientnet(x)
        res_out = self.resnet(x)

        combined = torch.cat((vit_out, eff_out, res_out), dim=1)
        return self.classifier(combined)
