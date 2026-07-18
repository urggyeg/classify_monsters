"""
Monster Classifier - Fast Recognition (ONNX Runtime + FAISS)

Target: <10ms per image on i5-10th gen CPU.
- MobileNetV3 backbone: ~3ms ONNX inference
- DINOv2 backbone: ~30ms ONNX inference (higher accuracy)
- Unknown monster detection via cosine similarity threshold
- Supports 200+ classes

Usage:
    python recognize.py --image path/to/image.png
    python recognize.py --image_dir path/to/cropped/
    python recognize.py --image path/to/image.png --top_k 3
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import faiss
import onnxruntime as ort
from PIL import Image
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class MonsterRecognizer:
    def __init__(self, model_dir, provider="CPUExecutionProvider"):
        model_dir = Path(model_dir)

        with open(model_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.class_names = self.meta["class_names"]
        self.embedding_dim = self.meta["embedding_dim"]
        self.input_size = self.meta["input_size"]
        self.backbone = self.meta.get("backbone", "unknown")
        self.unknown_threshold = self.meta.get("unknown_threshold", 0.5)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "monster_encoder.onnx"), opts, providers=[provider]
        )

        self.index = faiss.read_index(str(model_dir / "monster_index.faiss"))
        self.labels = np.load(str(model_dir / "labels.npy"))

        self._warmup()

    def _warmup(self):
        dummy = np.random.randn(1, 3, self.input_size, self.input_size).astype(np.float32)
        self.session.run(None, {"input": dummy})

    def _preprocess(self, image):
        if isinstance(image, str):
            image = Image.open(image)
        image = image.convert("RGB").resize((self.input_size, self.input_size), Image.BICUBIC)
        arr = np.array(image).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = arr.transpose(2, 0, 1)
        return arr[np.newaxis, ...]

    def _l2normalize(self, vec):
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        return vec / (norm + 1e-8)

    def extract_feature(self, image):
        inp = self._preprocess(image)
        (feature,) = self.session.run(None, {"input": inp})
        return self._l2normalize(feature).astype(np.float32)

    def classify(self, image, top_k=5):
        feature = self.extract_feature(image)
        t0 = time.perf_counter()
        D, I = self.index.search(feature, min(top_k, self.index.ntotal))
        search_ms = (time.perf_counter() - t0) * 1000

        results = []
        for rank, (score, idx) in enumerate(zip(D[0], I[0])):
            if idx == -1:
                continue
            cname = self.class_names[self.labels[idx]]
            results.append({
                "rank": rank + 1,
                "class": cname,
                "confidence": round(float(score), 4),
            })

        top_class = results[0]["class"] if results else None
        top_score = results[0]["confidence"] if results else 0.0
        is_unknown = top_score < self.unknown_threshold

        return {
            "class": "unknown" if is_unknown else top_class,
            "top_score": top_score,
            "is_unknown": is_unknown,
            "threshold": self.unknown_threshold,
            "results": results,
            "search_ms": round(search_ms, 2),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./model_output")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--benchmark", type=int, default=0,
                        help="Run N benchmark iterations")
    args = parser.parse_args()

    recognizer = MonsterRecognizer(args.model_dir)
    print(f"Loaded: {len(recognizer.class_names)} classes, "
          f"{recognizer.index.ntotal} vectors, "
          f"backbone={recognizer.backbone}, threshold={recognizer.unknown_threshold}")

    if args.threshold is not None:
        recognizer.unknown_threshold = args.threshold

    if args.benchmark > 0:
        test_img = None
        if args.image:
            test_img = args.image
        else:
            for f in Path(args.model_dir).parent.iterdir():
                if f.is_file() and f.suffix.lower() in EXTS:
                    test_img = str(f)
                    break
            if not test_img:
                data_dir = Path(args.model_dir).parent
                for d in data_dir.iterdir():
                    if d.is_dir() and d.name != "model_output":
                        for f in d.iterdir():
                            if f.is_file() and f.suffix.lower() in EXTS:
                                test_img = str(f)
                                break
                    if test_img:
                        break

        if not test_img:
            print("No test image found for benchmark.")
            return

        for _ in range(5):
            recognizer.classify(test_img)

        times = []
        for _ in range(args.benchmark):
            t0 = time.perf_counter()
            recognizer.classify(test_img)
            times.append((time.perf_counter() - t0) * 1000)

        print(f"\nBenchmark ({args.benchmark} runs, backbone={recognizer.backbone}):")
        print(f"  avg={np.mean(times):.2f}ms  p50={np.median(times):.2f}ms")
        print(f"  p95={np.percentile(times, 95):.2f}ms  min={np.min(times):.2f}ms")
        return

    image_paths = []
    if args.image:
        image_paths.append(args.image)
    if args.image_dir:
        for f in Path(args.image_dir).iterdir():
            if f.is_file() and f.suffix.lower() in EXTS:
                image_paths.append(str(f))

    if not image_paths:
        print("No images. Use --image or --image_dir.")
        return

    for img_path in image_paths:
        t0 = time.perf_counter()
        result = recognizer.classify(img_path, top_k=args.top_k)
        total_ms = (time.perf_counter() - t0) * 1000

        print(f"\n{'='*50}")
        print(f"Image: {img_path}")
        print(f"Result: {result['class']}  (score={result['top_score']:.4f}, "
              f"total={total_ms:.1f}ms, search={result['search_ms']:.2f}ms)")

        if result["is_unknown"]:
            print(f"  ** UNKNOWN MONSTER (score {result['top_score']:.4f} < threshold {result['threshold']}) **")

        for r in result["results"]:
            marker = " <--" if r["rank"] == 1 else ""
            print(f"  {r['rank']}. {r['class']}  ({r['confidence']:.4f}){marker}")


if __name__ == "__main__":
    main()
