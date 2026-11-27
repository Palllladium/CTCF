import torch
from torch import nn

from utils.spatial import SpatialTransformer


class TinyL2(nn.Module):
    """Exercise all three Mamba input-kernel names without its CUDA-only selective scan."""

    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.transformer = nn.Module()
        self.model.transformer.patch_embed = nn.Module()
        channels = 2 * config.image_channels
        self.model.transformer.patch_embed.proj = nn.Conv3d(channels, 3, 1)
        self.model.c1 = nn.Sequential(nn.Conv3d(channels, 3, 1))
        self.model.c2 = nn.Sequential(nn.Conv3d(channels, 3, 1))
        self.st = SpatialTransformer(config.img_size)

    def forward(self, mov, fix, init_flow=None, return_all_flows=False):
        inputs = torch.cat((mov, fix), 1)
        flow = 0.01 * (self.model.transformer.patch_embed.proj(inputs) + self.model.c1(inputs) + self.model.c2(inputs))
        if init_flow is not None:
            flow = flow + init_flow
        return self.st(mov, flow), flow
