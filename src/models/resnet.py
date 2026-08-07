# Code from: https://github.com/matin-ghorbani/ResNet-from-Scratch

import torch
import torch.nn as nn
from typing import Type



class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int=1) -> None:
        super().__init__()

        self.expansion = 1
        self.relu = nn.ReLU(inplace=True)

        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion)
        )
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.residual_function(x)
        x2 = self.shortcut(x)
        x = self.relu(x1 + x2)
        return x


class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()

        self.expansion = 4
        self.relu = nn.ReLU(inplace=True)

        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion)
        )
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.residual_function(x)
        x2 = self.shortcut(x)
        x = self.relu(x1 + x2)
        return x


class ResNet(nn.Module):
    def __init__(self, block: Type[nn.Module], layers: list, image_channels: int, num_classes: int, expansion: int, dropout: float = 0.0) -> None:
        super().__init__()

        self.in_channels = 64
        self.expansion = expansion
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.conv1 = nn.Sequential(
            nn.Conv2d(image_channels, self.in_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU()
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet Layers
        self.layer_1 = self._make_layers(block, layers[0], out_channels=64,  stride=1)
        self.layer_2 = self._make_layers(block, layers[1], out_channels=128, stride=2)
        self.layer_3 = self._make_layers(block, layers[2], out_channels=256, stride=2)
        self.layer_4 = self._make_layers(block, layers[3], out_channels=512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512 * self.expansion, num_classes)

    def _make_layers(self, block: Type[nn.Module], num_res_blocks: int, out_channels: int, stride: int):

        strides = [stride] + [1] * (num_res_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * self.expansion

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)

        x = self.layer_1(x)
        x = self.layer_2(x)
        x = self.layer_3(x)
        x = self.layer_4(x)

        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.dropout(x)
        x = self.fc1(x)
        return x


def build_ResNet(name: str, img_channels: int=3, num_classes: int=1000, dropout: float = 0.0) -> nn.Module:
    if name == "ResNet18":
        return ResNet(BasicBlock, [2, 2, 2, 2], img_channels, num_classes, 1, dropout)
    if name == "ResNet34":
        return ResNet(BasicBlock, [3, 4, 6, 3], img_channels, num_classes, 1, dropout)
    if name ==  "ResNet50":
        return ResNet(Block, [3, 4, 6, 3], img_channels, num_classes, 4, dropout)
    if name == "ResNet101":
        return ResNet(Block, [3, 4, 23, 3], img_channels, num_classes, 4, dropout)
    if name == "ResNet152":
        return ResNet(Block, [3, 8, 36, 3], img_channels, num_classes, 4, dropout)

    raise ValueError(f"ResNet of type {name} is not supported!")