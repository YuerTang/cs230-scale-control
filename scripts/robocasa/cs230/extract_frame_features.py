"""Frozen ResNet-18 features for the rendered anchor frames (render_anchor_frames.py output).

    python scripts/robocasa/cs230/extract_frame_features.py --splits train,val_seen,unseen_val

torchvision ResNet-18, ImageNet weights (IMAGENET1K_V1, local torch hub cache), eval mode, fc removed -> 512-d
global-average-pooled feature per 224x224 frame (JPEG-decoded, /255, ImageNet mean/std). No augmentation.
Output: <data_dir>/frames/<version>_<split>_resnet18.npz {rollout_id[N], v0[N,512] (pre-motion frame),
        V[N,50,512] (synchronised frames)} float16, rows in the order of the frames file (= the V5 npz order).
"""
import argparse
import io
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def main():
    import torch
    import torchvision
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default="train,val_seen,unseen_val")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    fd = os.path.join(cfg["v5"]["data_dir"], "frames")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for split in a.splits.split(","):
        assert split != "unseen_test"
        z = np.load(os.path.join(fd, f"{cfg['version']}_{split}_frames.npz"), allow_pickle=True)
        v5 = np.load(os.path.join(cfg["v5"]["data_dir"], f"{cfg['version']}_{split}.npz"), allow_pickle=True)
        assert list(map(str, z["rollout_id"])) == list(map(str, v5["meta_rollout_id"])), "frames/V5 row order mismatch"
        J = z["frames_jpeg"]
        N, F = J.shape
        out = np.zeros((N, F, 512), np.float16)
        with torch.no_grad():
            for i in range(N):
                ims = np.stack([np.asarray(Image.open(io.BytesIO(J[i, j])).convert("RGB")) for j in range(F)])
                x = torch.from_numpy(ims).to(dev).permute(0, 3, 1, 2).float() / 255.0
                out[i] = net((x - mean) / std).cpu().numpy().astype(np.float16)
        p = os.path.join(fd, f"{cfg['version']}_{split}_resnet18.npz")
        np.savez(p, rollout_id=z["rollout_id"], v0=out[:, 0], V=out[:, 1:])
        print(f"{split}: {N} rollouts x {F} frames -> {p}  (feature mean {out.mean():.3f}, std {out.std():.3f})")


if __name__ == "__main__":
    main()
