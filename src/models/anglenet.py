import torch
import torch.nn as nn
import torch.nn.functional as F



class AngleNet(nn.Module):
    def __init__(self, img_channels: int, image_size: int, filters: list=[16, 32, 64, 128]) -> None:
        super().__init__()

        dims = [img_channels*2, *filters]
        shape_before_flattening = int(image_size / (2**len(filters)))

        # Convolutional Network
        layers = []
        for idx, f in enumerate(filters):
            layers.append(nn.Conv2d(dims[idx], f, kernel_size=3, padding="same", stride=1))
            layers.append(nn.ReLU())
            layers.append(nn.Conv2d(f, f, kernel_size=3, padding=1, stride=1))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm2d(f))
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.conv_layers = nn.Sequential(*layers)

        self.flatten = nn.Flatten()

        # FC Network
        self.fc = nn.Sequential(
            nn.Linear(shape_before_flattening**2 * filters[-1], 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2)
        )

    def forward(self, image_A: torch.Tensor, image_B: torch.Tensor) -> torch.Tensor:
        x = torch.cat((image_A, image_B), dim=1)
        x = self.conv_layers(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class AngleLoss(nn.Module):
    def __init__(self, eps=1e-10):
        super().__init__()
        self.eps = eps
        
    def forward(self, predictions :torch.Tensor, targets: torch.Tensor):
        predictions = predictions / (predictions.norm(dim=1, keepdim=True) + self.eps) # Normalise
        targets = targets / (targets.norm(dim=1, keepdim=True) + self.eps)             # Normalise 
        loss = (1 - (predictions * targets).sum(dim=1)).mean()
        return loss


def build_AngleNet(img_channels: int=3, image_size: int=304, filters: list=[16, 32, 64, 128]) -> nn.Module:
    return AngleNet(img_channels, image_size, filters)