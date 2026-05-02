""" CNN + anthropometric feature fusion network """
import torch
import torch.nn as nn
import torchvision.models as models

class FusionNet(nn.Module):
    def __init__(self, pretrained=True, anthro_dim=5, dropout=0.3):
        super().__init__()
        backbone = models.resnet18(pretrained=pretrained)
        # remove last fc
        num_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.ann = nn.Sequential(
            nn.Linear(num_feats + anthro_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        self.reg_head = nn.Linear(64, 1)  # BMI regression
        self.cls_head = nn.Linear(64, 1)  # gender (sigmoid)

    def forward(self, image, anthro_features):
        x = self.backbone(image)               # [B, num_feats]
        x = torch.cat([x, anthro_features], dim=1)
        x = self.ann(x)
        bmi = self.reg_head(x)
        gender = self.cls_head(x)
        return bmi.squeeze(1), gender.squeeze(1)
