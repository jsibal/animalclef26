"""Common inputs and deterministic cluster names for AnimalCLEF."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def location(variable, name):
    configured = os.environ.get(variable)
    if configured:
        return Path(configured).expanduser().resolve()
    sibling = ROOT.parent / name
    return sibling if sibling.exists() else ROOT / name


RAW = location("MPV_RAW_DIR", "animal-clef-26-zcu-fav")
DATASETS = location("MPV_DATASETS_DIR", "datasets")
CHECKPOINTS = location("MPV_CHECKPOINTS_DIR", "checkpoints")
RESULTS = location("MPV_RESULTS_DIR", "results")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def numbered(dataset, ids, labels):
    numbers = {}
    return {key: f"cluster_{dataset}_{numbers.setdefault(label, len(numbers) + 1)}"
            for key, label in zip(ids, labels, strict=True)}


def image_root():
    """Use the final segmented export when it exists, otherwise the raw images."""
    segmented = DATASETS / "segmented_mpv_final"
    return segmented if (segmented / "metadata.csv").is_file() else RAW


def extract_embeddings(rows, checkpoint, output, model, size, batch_size=8):
    """Extract normalized offline model vectors; resume from a complete matching cache."""
    import hashlib
    import json
    import numpy as np
    import torch
    import timm
    from PIL import Image, ImageOps
    from safetensors.torch import load_file

    root = image_root()
    ids = np.asarray([row["image_id"] for row in rows])
    paths = [root / row["path"] for row in rows]
    if not all(path.is_file() for path in paths):
        missing = next(path for path in paths if not path.is_file())
        raise FileNotFoundError(f"Missing image: {missing}")
    weights = checkpoint / "model.safetensors" if checkpoint.is_dir() and model == "miewid" else checkpoint
    if checkpoint.is_dir() and model == "mega":
        weights = checkpoint / "pytorch_model.bin"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing model weights: {weights}")
    stamp = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    stamp.append((str(weights), weights.stat().st_size, weights.stat().st_mtime_ns))
    signature = hashlib.sha256(json.dumps(["embedding-v3", model, size, stamp]).encode()).hexdigest()
    if output.is_file():
        with np.load(output) as cached:
            if (cached["signature"].item() == signature
                    and np.array_equal(cached["image_ids"].astype(str), ids.astype(str))):
                return cached["features"].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model == "miewid":
        from salamander import load_miewid
        if weights.suffix == ".pt":
            # CzechLynx ArcFace checkpoint stores the same inference graph as MiewID.
            state = torch.load(weights, map_location="cpu", weights_only=False)["backbone_state"]
            from tempfile import NamedTemporaryFile
            from safetensors.torch import save_file
            with NamedTemporaryFile(suffix=".safetensors") as temporary:
                save_file({k: v.contiguous() for k, v in state.items()}, temporary.name)
                infer = load_miewid(temporary.name, str(device))
        else:
            infer = load_miewid(weights, str(device))
    elif model == "mega":
        from timm.models.swin_transformer import checkpoint_filter_fn
        config = json.loads((checkpoint / "config.json").read_text())
        network = timm.create_model(config["architecture"], pretrained=False,
                                    num_classes=0, global_pool="avg", img_size=size)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        network.load_state_dict(checkpoint_filter_fn(state, network), strict=True)
        network = network.eval().to(device)

        def infer(batch):
            with torch.inference_mode():
                return network(torch.from_numpy(batch).to(device)).float().cpu().numpy()
    else:
        raise ValueError(f"Unknown model: {model}")

    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    vectors = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            interpolation = Image.Resampling.BICUBIC if size == 512 else Image.Resampling.BILINEAR
            image = image.resize((size, size), interpolation)
            pixels = np.asarray(image, dtype=np.float32) / 255
            batch.append(((pixels - mean) / std).transpose(2, 0, 1))
        vectors.append(infer(np.stack(batch)))
        if start == 0 or start + batch_size >= len(paths) or start // batch_size % 25 == 0:
            print(f"{output.name}: {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    features = np.concatenate(vectors).astype(np.float32)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, signature=signature, image_ids=ids, features=features)
    temporary.replace(output)
    return features
