"""Reconstruction losses."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def build_vgg(arch="vgg16", weights="imagenet"):
    """Frozen, single-channel VGG feature extractor for perceptual losses.

    Args:
        arch: ``vgg16`` or ``vgg19``.
        weights: ``"imagenet"`` (downloaded on first use) or ``None`` for random weights.
    """
    if weights not in ("imagenet", None):
        raise ValueError(f"unknown VGG weights {weights!r}; expected 'imagenet' or None")
    builder = getattr(torchvision.models, arch)
    net = builder(weights="IMAGENET1K_V1" if weights == "imagenet" else None).features[0:15]
    rgb_weights = net[0].weight
    net[0] = nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    net[0].weight = nn.Parameter(rgb_weights.mean(dim=1, keepdim=True))
    net.eval()
    net.requires_grad_(False)
    return net


def l2_loss(x, target):
    """Summed squared error of complex tensors."""
    return F.mse_loss(torch.view_as_real(x), torch.view_as_real(target), reduction="sum")


def perceptual_loss(vgg, x, target, spec):
    """Weighted VGG feature distance of ``[frames, 1, x, y]`` complex images."""
    if spec.mode == "magnitude":
        distance = F.mse_loss(vgg(x.abs()), vgg(target.abs()), reduction="sum")
    elif spec.mode == "complex":
        distance = F.mse_loss(vgg(x.real), vgg(target.real), reduction="sum")
        distance = distance + F.mse_loss(vgg(x.imag), vgg(target.imag), reduction="sum")
    else:
        raise ValueError(f"unknown perceptual mode {spec.mode!r}")
    return spec.weight * distance
