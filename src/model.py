import torch
import torch.nn as nn


class Model(nn.Module):

    def __init__(self, num_feature):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(num_feature, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 10)

        )

    def forward(self, x):

        return self.network(x)

    # custom weight initialization
    def weight_initialize(self, layer):

        if isinstance(layer, nn.Linear):

            nn.init.kaiming_normal_(layer.weight)

            nn.init.zeros_(layer.bias)