import torch.nn as nn
import torchvision.models as models

class SimplePoseNet(nn.Module):
    def __init__(self, num_keypoints=17, default_weights=True):
        super().__init__()

        if default_weights: resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        else: resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.deconv_layers = nn.Sequential(
            self._make_deconv_layer(2048, 256),
            self._make_deconv_layer(256, 256),
            self._make_deconv_layer(256, 256),
        )
        self.final_layer = nn.Conv2d(256, num_keypoints, kernel_size=1)

    def _make_deconv_layer(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.deconv_layers(x)
        return self.final_layer(x)


class JointsMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.MSELoss(reduction="none")

    def forward(self, pred_heatmaps, target_heatmaps, target_weights):
        loss = self.criterion(pred_heatmaps, target_heatmaps)
        return (loss * target_weights).mean()