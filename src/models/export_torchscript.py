"""Export a trained FusionNet checkpoint to TorchScript."""

import argparse

import torch

from src.models.fusion_model import FusionNet


def export_torchscript(model_path, out_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    model = FusionNet(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_feats = torch.randn(1, 5)
    traced = torch.jit.trace(model, (dummy_img, dummy_feats))
    traced.save(out_path)
    print(f"Saved TorchScript model to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/fusion_best.pth")
    parser.add_argument("--out", default="models/fusion_best.pt")
    args = parser.parse_args()
    export_torchscript(args.model, args.out)
