"""Frozen LPIPS-VGG from the already approved files; all downloads are blocked."""

import importlib.metadata as metadata
import os
from pathlib import Path
import sys
import urllib.request

import torch
from torch import nn

from cache_data import digest

BACKBONE_SHA = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
CALIBRATION_SHA = "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868"


def offline_lpips(root, device):
    root = Path(root)
    home = root / ".cache-training/torch"
    backbone = home / "hub/checkpoints/vgg16-397923af.pth"
    calibration = Path(metadata.distribution("lpips").locate_file("lpips/weights/v0.1/vgg.pth"))
    identity = {}
    for key, path, checksum in (("backbone", backbone, BACKBONE_SHA), ("calibration", calibration, CALIBRATION_SHA)):
        if digest(path) != checksum:
            raise ValueError("Approved LPIPS weight hash mismatch: " + str(path))
        identity[key] = {"sha256": checksum, "bytes": path.stat().st_size}
    os.environ["TORCH_HOME"] = str(home)
    torch.hub.set_dir(str(home / "hub"))

    def audit(event, args):
        if event in {"urllib.Request", "socket.getaddrinfo", "socket.connect", "socket.sendto"}:
            raise RuntimeError("Offline training blocked network operation: " + event)

    def denied(*args, **kwargs):
        raise RuntimeError("Offline training blocked a download entry point")

    sys.addaudithook(audit)
    urllib.request.urlopen = denied
    torch.hub.urlopen = denied
    torch.hub.download_url_to_file = denied
    import lpips

    metric = lpips.LPIPS(net="vgg", version="0.1", pretrained=True, pnet_rand=False,
                         pnet_tune=False, model_path=str(calibration), eval_mode=True, verbose=False)
    metric.to(device).eval().requires_grad_(False)
    return metric, identity


class RenderLoss(nn.Module):
    def __init__(self, perceptual, weight=0.15):
        super().__init__()
        self.perceptual = perceptual.eval().requires_grad_(False)
        self.weight = weight

    def forward(self, prediction, target):
        # Call outside the model autocast context: LPIPS and L1 use float32.
        prediction, target = prediction.float(), target.float()
        l1 = (prediction - target).abs().mean()
        perceptual = self.perceptual(2 * prediction - 1, 2 * target - 1).mean()
        return {"loss": l1 + self.weight * perceptual, "l1": l1, "lpips": perceptual}
