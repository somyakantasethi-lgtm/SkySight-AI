"""Self-contained OSNet (Omni-Scale Network) backbone for person re-identification.

Architecture matches TorchReID's ``torchreid.models.osnet`` so the official
pre-trained weights (Market/MSMT17) can be loaded directly. Only the feature
extractor is needed at inference time - the classification head is dropped.

Reference:
    Zhou et al. "Omni-Scale Feature Learning for Person Re-Identification" (ICCV 2019)
    https://github.com/KaiyangZhou/deep-person-reid
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_HF_BASE = "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"

# Short model name -> checkpoint file in the official TorchReID HF repository.
WEIGHT_FILES: dict[str, str] = {
    "osnet_x0_25_msmt17": "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "osnet_x0_5_msmt17": "osnet_x0_5_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "osnet_x0_75_msmt17": "osnet_x0_75_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "osnet_x1_0_msmt17": "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "osnet_ibn_x1_0_msmt17": "osnet_ibn_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "osnet_x0_25_imagenet": "osnet_x0_25_imagenet.pth",
    "osnet_x0_5_imagenet": "osnet_x0_5_imagenet.pth",
    "osnet_x0_75_imagenet": "osnet_x0_75_imagenet.pth",
    "osnet_x1_0_imagenet": "osnet_x1_0_imagenet.pth",
}

# name -> (channels, use_instance_norm)
_MODEL_SPECS: dict[str, tuple[list[int], bool]] = {
    "osnet_x0_25": ([16, 64, 96, 128], False),
    "osnet_x0_5": ([32, 128, 192, 256], False),
    "osnet_x0_75": ([48, 192, 288, 384], False),
    "osnet_x1_0": ([64, 256, 384, 512], False),
    "osnet_ibn_x1_0": ([64, 256, 384, 512], True),
}


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class ConvLayer(nn.Module):
    """7x7 stem: conv + norm + relu."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, IN=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.InstanceNorm2d(out_channels, affine=True) if IN else nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """1x1 (linear) + depthwise 3x3 (nonlinear)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, groups=out_channels, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(self.bn(x))


class ChannelGate(nn.Module):
    """Channel-wise gating conditioned on global context."""

    def __init__(self, in_channels, num_gates=None, reduction=16):
        super().__init__()
        num_gates = num_gates or in_channels
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=True, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction, num_gates, kernel_size=1, bias=True, padding=0)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        gates = self.global_avgpool(x)
        gates = self.fc2(self.relu(self.fc1(gates)))
        return x * self.gate_activation(gates)


class OSBlock(nn.Module):
    """Omni-Scale block: four depthwise streams with 1, 2, 3 and 4 layers."""

    def __init__(self, in_channels, out_channels, IN=False, bottleneck_reduction=4):
        super().__init__()
        mid_channels = out_channels // bottleneck_reduction
        lw = lambda: LightConv3x3(mid_channels, mid_channels)  # noqa: E731
        self.conv1 = Conv1x1(in_channels, mid_channels)
        self.conv2a = lw()
        self.conv2b = nn.Sequential(lw(), lw())
        self.conv2c = nn.Sequential(lw(), lw(), lw())
        self.conv2d = nn.Sequential(lw(), lw(), lw(), lw())
        self.gate = ChannelGate(mid_channels)
        self.conv3 = Conv1x1Linear(mid_channels, out_channels)
        self.downsample = Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None
        self.IN = nn.InstanceNorm2d(out_channels, affine=True) if IN else None

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out = x3 + identity
        if self.IN is not None:
            out = self.IN(out)
        return F.relu(out)


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
class OSNet(nn.Module):
    def __init__(self, channels: list[int], IN: bool = False, feature_dim: int = 512, num_classes: int = 1000):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3, IN=IN)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(2, channels[0], channels[1], reduce_spatial_size=True, IN=IN)
        self.conv3 = self._make_layer(2, channels[1], channels[2], reduce_spatial_size=True)
        self.conv4 = self._make_layer(2, channels[2], channels[3], reduce_spatial_size=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    @staticmethod
    def _make_layer(num_blocks, in_channels, out_channels, reduce_spatial_size, IN=False):
        layers: list[nn.Module] = [OSBlock(in_channels, out_channels, IN=IN)]
        for _ in range(1, num_blocks):
            layers.append(OSBlock(out_channels, out_channels, IN=IN))
        if reduce_spatial_size:
            layers.append(nn.Sequential(Conv1x1(out_channels, out_channels), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = self.global_avgpool(x)
        v = v.view(v.size(0), -1)
        return self.fc(v)


def build_osnet(model_name: str) -> OSNet:
    """Instantiate an OSNet variant by short name, e.g. ``osnet_x0_25_msmt17``."""
    key = model_name.lower()
    for suffix in ("_msmt17", "_imagenet"):
        key = key.removesuffix(suffix)
    if key not in _MODEL_SPECS:
        raise ValueError(f"Unknown OSNet variant '{model_name}'. Known variants: {sorted(WEIGHT_FILES)}")
    channels, use_in = _MODEL_SPECS[key]
    return OSNet(channels, IN=use_in)


def weight_url(model_name: str) -> str:
    return _HF_BASE + WEIGHT_FILES[model_name.lower()]


def download_weights(model_name: str, weights_dir: str | os.PathLike, timeout: float = 120.0) -> Path:
    name = model_name.lower()
    if name not in WEIGHT_FILES:
        raise ValueError(f"Unknown OSNet variant '{model_name}'. Known variants: {sorted(WEIGHT_FILES)}")
    target = Path(weights_dir) / (name + ".pth")
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = weight_url(name)
    req = urllib.request.Request(url, headers={"User-Agent": "skysight-ai/1.0"})
    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, target)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return target


def load_osnet_weights(model: nn.Module, model_name: str, weights_dir: str | os.PathLike) -> int:
    """Download (if needed) and load official weights into ``model``.

    Returns the number of matched parameter tensors. Raises if nothing matches,
    which normally indicates a corrupted or unexpected checkpoint.
    """
    ckpt_path = download_weights(model_name, weights_dir)
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unexpected checkpoint format in {ckpt_path}")

    model_state = model.state_dict()
    matched, discarded = 0, []
    new_state = {}
    for key, value in checkpoint.items():
        clean = key[7:] if key.startswith("module.") else key
        if clean in model_state and model_state[clean].shape == value.shape:
            new_state[clean] = value
            matched += 1
        else:
            discarded.append(clean)
    if matched == 0:
        raise RuntimeError(f"No layers matched the OSNet checkpoint {ckpt_path}")
    missing = [k for k in model_state if k not in new_state]
    # The only keys allowed to be missing are the classification head.
    critical_missing = [k for k in missing if not k.startswith("classifier.")]
    if critical_missing:
        raise RuntimeError(f"OSNet checkpoint is missing layers: {critical_missing[:5]}")
    model_state.update(new_state)
    model.load_state_dict(model_state)
    return matched
