"""
Monster Classifier - Training Pipeline
Supports DINOv2 (high accuracy) and MobileNetV3 (fast inference <10ms).
Exports ONNX for production CPU inference. Builds FAISS index for k-NN.

Usage:
    python train.py --data_dir "D:/monster images" --backbone mobilenetv3
    python train.py --data_dir "D:/monster images" --backbone dinov2
"""

import os
import sys
import json
import argparse
import numpy as np
import faiss
import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

INPUT_SIZE = 224

BACKBONE_CONFIG = {
    "dinov2": {"embed_dim": 384, "hub_name": "dinov2_vits14"},
    "mobilenetv3": {"embed_dim": 960},
}


class BackboneWrapper(nn.Module):
    def __init__(self, backbone, backbone_type):
        super().__init__()
        self.backbone = backbone
        self.backbone_type = backbone_type

    def forward(self, x):
        return self.backbone(x)


def load_backbone(backbone_type, device="cpu"):
    if backbone_type == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
        model = model.to(device).eval()
        return BackboneWrapper(model, "dinov2"), 384

    elif backbone_type == "mobilenetv3":
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
        model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        model.classifier = nn.Identity()
        model = model.to(device).eval()
        return BackboneWrapper(model, "mobilenetv3"), 960

    else:
        raise ValueError(f"Unknown backbone: {backbone_type}")


def load_dataset(data_dir):
    data_dir = Path(data_dir)
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    paths, labels = [], []
    for cname in class_names:
        cdir = data_dir / cname
        for f in cdir.iterdir():
            if f.is_file() and f.suffix.lower() in EXTS:
                paths.append(str(f))
                labels.append(class_to_idx[cname])

    print(f"Loaded {len(paths)} images across {len(class_names)} classes")
    return paths, np.array(labels), class_names


def preprocess_image(img, size=INPUT_SIZE):
    img = img.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr).float()


def extract_features(paths, wrapper, batch_size=16, device="cpu"):
    wrapper.eval()
    all_features = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Extracting features"):
        batch_paths = paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                tensors.append(preprocess_image(Image.open(p)))
            except Exception as e:
                print(f"  Skipping {p}: {e}")
                tensors.append(preprocess_image(Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))))
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = wrapper(batch)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        all_features.append(emb.cpu().numpy())
    return np.vstack(all_features).astype("float32")


def export_onnx(wrapper, output_path):
    wrapper.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        wrapper, dummy, output_path,
        input_names=["input"], output_names=["feature"],
        opset_version=17, do_constant_folding=True,
    )
    print(f"ONNX exported: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./model_output")
    parser.add_argument("--backbone", type=str, default="mobilenetv3",
                        choices=["dinov2", "mobilenetv3"],
                        help="dinov2=high accuracy, mobilenetv3=fast <10ms")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--unknown_threshold", type=float, default=0.5)
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if args.use_gpu and torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, Backbone: {args.backbone}")

    wrapper, embed_dim = load_backbone(args.backbone, device)
    print(f"  embed_dim={embed_dim}")

    paths, labels, class_names = load_dataset(args.data_dir)
    features = extract_features(paths, wrapper, batch_size=args.batch_size, device=device)

    index = faiss.IndexFlatIP(embed_dim)
    index.add(features)
    print(f"FAISS index: {index.ntotal} vectors, dim={embed_dim}")

    out_dir = Path(args.output_dir)
    faiss.write_index(index, str(out_dir / "monster_index.faiss"))
    np.save(str(out_dir / "labels.npy"), labels)

    onnx_path = str(out_dir / "monster_encoder.onnx")
    export_onnx(wrapper, onnx_path)

    meta = {
        "class_names": class_names,
        "backbone": args.backbone,
        "embedding_dim": embed_dim,
        "input_size": INPUT_SIZE,
        "num_images": len(paths),
        "num_classes": len(class_names),
        "unknown_threshold": args.unknown_threshold,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Output: {args.output_dir}")


if __name__ == "__main__":
    main()
