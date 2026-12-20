import torch
import torch.nn as nn


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):
        return self.block(x)


class CentralizedCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.block1 = ConvBlock(3, 64)
        self.block2 = ConvBlock(64, 128)
        self.block3 = ConvBlock(128, 256)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Linear(256, 256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, 1)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.classifier(x)

        return x.squeeze(1)