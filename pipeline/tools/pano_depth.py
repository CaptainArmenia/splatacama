"""Monocular depth for 360 panoramas with Depth Any Panoramas (DAP, Insta360 Research, CVPR 2026).

DAP is a panoramic depth foundation model (a DINOv3-Large encoder with a depth head and a sky head, trained on two
million indoor and outdoor panoramas). Its code is in tools/dap (github.com/Insta360-Research-Team/DAP, licence
CC BY-NC 4.0: non-commercial, with credit) and its weights in tools/dap/weights (Hugging Face
Insta360-Research/DAP-weights). Run with its environment, on the Mac's GPU:

  tools/dap/.venv/bin/python tools/pano_depth.py <out dir> <pano.jpg>... [--width 1024 2048]

Writes <out dir>/<pano name>_w<width>.npz for each width (the model was trained at 1024 x 512; wider inputs give
finer edges but less sure distances): `depth`, the model's distance along each pixel's ray in metres (its own scale:
tools/pano_depth_fit.py fits it to the site's reconstruction), and `sky`, its sky probability.
"""
import argparse
import os
import sys

import numpy as np
import torch
import yaml
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dap")
METRES = 100.0   # the model's output of 1 is 100 m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("panos", nargs="+")
    ap.add_argument("--width", type=int, nargs="+", default=[1024])
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    panos = [os.path.abspath(p) for p in args.panos]
    os.makedirs(out, exist_ok=True)

    # The model finds its DINOv3 code by a path relative to the repository
    os.chdir(DAP)
    sys.path.insert(0, DAP)
    from networks.models import make
    import networks.dap  # noqa: F401  (registers the model)

    config = yaml.safe_load(open(os.path.join(DAP, "config", "infer.yaml")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = make(config["model"])
    state = torch.load(os.path.join(DAP, "weights", "model.pth"), map_location="cpu")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"weights: {len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
    model = model.to(device).eval()

    for path in panos:
        pano = Image.open(path).convert("RGB")
        name = os.path.splitext(os.path.basename(path))[0]
        for width in args.width:
            img = np.asarray(pano.resize((width, width // 2), Image.LANCZOS), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.inference_mode():
                outputs = model(tensor)
            depth = outputs["pred_depth"][0].squeeze().float().cpu().numpy() * METRES
            sky = outputs["pred_mask"][0].squeeze().float().cpu().numpy()
            np.savez_compressed(os.path.join(out, f"{name}_w{width}.npz"), depth=depth.astype(np.float32),
                                sky=sky.astype(np.float32))
            land = depth[sky < 0.5]
            print(f"{name} w{width}: depth {np.percentile(land, [1, 50, 99]).round(1).tolist()} m, "
                  f"sky {100 * (sky > 0.5).mean():.0f}%")


if __name__ == "__main__":
    main()
