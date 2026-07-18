"""
Monster Classifier - Incremental Class Addition

Add new monster classes or more images without full retrain.
Extracts features and appends to the existing FAISS index.

Usage:
    python add_classes.py --model_dir "./model_output" --new_data "./new_monsters"

    new_monsters/
      new_monster_A/
        img1.png
        img2.png
      new_monster_B/
        img1.png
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
    for i in tqdm(range(0, len(paths), batch_size), desc="Features"):
        batch_paths = paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                tensors.append(preprocess_image(Image.open(p)))
            except Exception as e:
                print(f"  Skip {p}: {e}")
                tensors.append(preprocess_image(Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))))
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = wrapper(batch)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        all_features.append(emb.cpu().numpy())
    return np.vstack(all_features).astype("float32")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--new_data", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    with open(model_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = "cuda" if args.use_gpu and torch.cuda.is_available() else "cpu"
    backbone_type = meta.get("backbone", "mobilenetv3")
    print(f"Device: {device}, Backbone: {backbone_type}")

    wrapper, embed_dim = load_backbone(backbone_type, device)

    index = faiss.read_index(str(model_dir / "monster_index.faiss"))
    labels = np.load(str(model_dir / "labels.npy"))
    existing_names = set(meta["class_names"])
    existing_count = index.ntotal

    new_data_dir = Path(args.new_data)
    new_classes = sorted([d.name for d in new_data_dir.iterdir() if d.is_dir()])
    print(f"Found {len(new_classes)} class folders")

    all_new_paths = []
    all_new_labels = []

    for cname in new_classes:
        if cname in existing_names:
            label_idx = meta["class_names"].index(cname)
            print(f"  '{cname}' exists (idx={label_idx}), adding images")
        else:
            label_idx = len(meta["class_names"])
            meta["class_names"].append(cname)
            print(f"  New class '{cname}' (idx={label_idx})")

        cdir = new_data_dir / cname
        for f in cdir.iterdir():
            if f.is_file() and f.suffix.lower() in EXTS:
                all_new_paths.append(str(f))
                all_new_labels.append(label_idx)

    if not all_new_paths:
        print("No new images found.")
        return

    print(f"\nExtracting features for {len(all_new_paths)} images...")
    new_features = extract_features(all_new_paths, wrapper, batch_size=args.batch_size, device=device)

    index.add(new_features)
    labels = np.concatenate([labels, np.array(all_new_labels)])

    faiss.write_index(index, str(model_dir / "monster_index.faiss"))
    np.save(str(model_dir / "labels.npy"), labels)

    meta["num_images"] = len(labels)
    meta["num_classes"] = len(meta["class_names"])
    with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone! {existing_count} -> {index.ntotal} vectors, {len(meta['class_names'])} classes")


if __name__ == "__main__":
    main()
