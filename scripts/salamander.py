"""Final salamander clustering and optional GPU feature extraction."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from segment_dataset import yellow_spots
from utils import CHECKPOINTS, DATASETS, RESULTS, RAW, ROOT, read_csv

DATASET = "SalamanderID2025"
GLOBAL_FIELDS = ("miewid_cosine", "mega_cosine", "miewid_reciprocal")
METHODS = ("disk", "aliked", "superpoint")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
worker = local()
SOURCE = (DATASETS / "segmented_mpv_final" if (DATASETS / "segmented_mpv_final/metadata.csv").is_file()
          else RAW)
OUTPUT = RESULTS / "salamander_mpv_final"
THRESHOLDS = {"disk": .90, "aliked": .35, "superpoint": .35}


@dataclass
class Photo:
    image_id: str
    path: Path
    view: str
    split: str
    identity: str

def load_photos(root):
    photos = []
    for row in read_csv(root / "metadata.csv"):
        if row["dataset"] != DATASET:
            continue
        path = Path(row["path"])
        view = (row["orientation"] or "").strip().lower()
        if path.parts[:2] != ("images", DATASET) or ".." in path.parts:
            raise ValueError(f"Neplatná cesta: {path}")
        image_id, split = row["image_id"], row["split"]
        if not image_id or not view or split not in {"train", "test"}:
            raise ValueError(f"Chybí image_id, pohled nebo split: {row}")
        if split == "train" and not row["identity"]:
            raise ValueError(f"Chybí trénovací identita pro {image_id}")
        photos.append(Photo(image_id, path, view, split, row["identity"] if split == "train" else ""))
    if not photos or len({photo.image_id for photo in photos}) != len(photos):
        raise ValueError("Chybí mloci nebo mají duplicitní image_id")
    return photos

def partition(photos, seed):
    identities = sorted({photo.identity for photo in photos if photo.split == "train"})
    if len(identities) < 4:
        raise ValueError("Pro oddělené ladění prahu jsou potřeba alespoň čtyři trénovací identity")
    rng = np.random.default_rng(seed)
    held_out = set(rng.permutation(identities)[:max(1, round(0.25 * len(identities)))])
    groups = defaultdict(list)
    for index, photo in enumerate(photos):
        split = photo.split
        if split == "train" and photo.identity in held_out:
            split = "val"
        groups[split, photo.view].append(index)
    return dict(groups)

def cluster_positions(scores, threshold, *, linkage="average"):
    if len(scores) <= 1:
        return np.zeros(len(scores), dtype=int)
    from sklearn.cluster import AgglomerativeClustering

    distances = 1 - np.clip(scores, 0, 1).astype(np.float64)
    np.fill_diagonal(distances, 0)
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=linkage,
                                   distance_threshold=1 - threshold).fit_predict(distances)

def score_matrices(groups, pairs, scores):
    matrices = {key: np.zeros((len(indices), len(indices)), dtype=np.float32)
                for key, indices in groups.items()}
    offsets = {index: offset for indices in groups.values() for offset, index in enumerate(indices)}
    for (a, b, split, view), score in zip(pairs, scores):
        matrix = matrices[split, view]
        matrix[offsets[a], offsets[b]] = matrix[offsets[b], offsets[a]] = score
    return matrices

def fit_pair_model(values, train, truth):
    model = HistGradientBoostingClassifier(max_leaf_nodes=15, min_samples_leaf=15,
                                           l2_regularization=1.0, early_stopping=False, random_state=42)
    model.fit(values[train], truth[train])
    return model

def elapsed_days(root, rows):
    dates = {row["image_id"]: date.fromisoformat(row["date"]).toordinal()
             for row in read_csv(root / "metadata.csv") if row["dataset"] == DATASET and row["date"]}
    first = np.asarray([dates.get(row["image_id_a"], np.nan) for row in rows])
    second = np.asarray([dates.get(row["image_id_b"], np.nan) for row in rows])
    return np.abs(first - second)

def classify(photos, groups, pairs, features, train, truth):
    scores = fit_pair_model(features, train, truth).predict_proba(features)[:, 1]
    matrices = score_matrices(groups, pairs, scores)
    predictions = {}
    next_id = 1
    for (split, view), indices in sorted(groups.items()):
        if split != "test":
            continue
        labels = cluster_positions(matrices[split, view], .15)
        names = {label: f"cluster_{DATASET}_{number}" for number, label in
                 enumerate(dict.fromkeys(labels), next_id)}
        predictions.update({photos[index].image_id: names[label] for index, label in zip(indices, labels)})
        next_id += len(names)
    return predictions

def input_image(root, relative):
    # This export already has black backgrounds and no separate masks.
    # Crop the bounding box without dropping disconnected yellow markings.
    with Image.open(root / relative) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    bounds = image.convert("L").point(lambda value: 255 if value > 16 else 0).getbbox()
    if not bounds:
        raise ValueError(f"Empty foreground: {relative}")
    return image.crop(bounds)

def prepare_pixels(image, size):
    inside = size - 2 * max(1, size // 28)
    fitted = ImageOps.contain(image, (inside, inside), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    rgb = np.asarray(canvas, dtype=np.float32) / np.float32(255)
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)

def unit_vectors(features):
    features = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Model vrátil nulové nebo neplatné embeddingy")
    return features / norms

def load_miewid(checkpoint, device_name):
    import torch
    import timm
    from safetensors.torch import load_file

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"PyTorch v tomto prostředí nemá dostupné CUDA ({device}).")

    # Inference část MiewID-msv3: EfficientNet, naučený GeM a BatchNorm.
    # Viz modelování Conservation X Labs; trénovací klasifikační hlava zde nemá vliv.
    backbone = timm.create_model("efficientnetv2_rw_m", pretrained=False, num_classes=0)
    normalization = torch.nn.BatchNorm1d(backbone.num_features)
    checkpoint_weights = load_file(str(checkpoint), device="cpu")
    backbone_weights = {key[9:]: value for key, value in checkpoint_weights.items()
                        if key.startswith("backbone.") and key != "backbone.global_pool.p"}
    bn_weights = {key[3:]: value for key, value in checkpoint_weights.items() if key.startswith("bn.")}
    power = checkpoint_weights.get("backbone.global_pool.p")
    if power is None or power.numel() != 1 or not torch.isfinite(power).all() or power.item() <= 0:
        raise ValueError("Checkpoint musí obsahovat kladný parametr GeM z MiewID-msv3")
    backbone.load_state_dict(backbone_weights)
    normalization.load_state_dict(bn_weights)
    backbone.to(device).eval()
    normalization.to(device).eval()
    power = power.to(device).reshape(())

    def infer(pixels):
        with torch.inference_mode():
            maps = backbone.forward_features(torch.from_numpy(pixels).to(device))
            pooled = maps.clamp_min(1e-6).pow(power).mean(dim=(-2, -1)).pow(power.reciprocal())
            return normalization(pooled).cpu().numpy()

    return infer

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def file_stamp(path):
    stat = path.stat()
    try:
        location = path.relative_to(ROOT)
    except ValueError:
        try:
            location = Path("datasets/segmented_mpv_final") / path.relative_to(SOURCE)
        except ValueError:
            location = Path("checkpoints") / path.relative_to(CHECKPOINTS)
    return str(location), stat.st_size, stat.st_mtime_ns

def save_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

def image_fingerprint(root, photos):
    stamps = []
    for photo in photos:
        relative = photo.path
        image = root / relative
        mask = root / "masks" / Path(*relative.parts[1:-1], relative.name + ".png")
        stamps.append([photo.image_id, file_stamp(image), file_stamp(mask) if mask.is_file() else None])
    return fingerprint(["mpv-final-bbox-v1", stamps])

def encode_globals(root, photos, args, device, torch):
    image_signature = image_fingerprint(root, photos)
    specifications = (("miewid", 512, [args.miewid]),
                      ("mega", 224, [args.mega / "config.json", args.mega / "pytorch_model.bin"]))
    embeddings = {}
    for name, size, weight_files in specifications:
        key = fingerprint(["globals-1", image_signature, name, size, str(device),
                           [file_stamp(path) for path in weight_files]])
        cache = args.output / f"embedding_{name}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as data:
                if data["signature"].item() == key:
                    embeddings[name] = data["features"]
                    print(f"{name}: načteno {len(photos)} embeddingů z cache.", flush=True)
                    continue
        if name == "miewid":
            infer = load_miewid(args.miewid, str(device))
        else:
            import timm

            model = timm.create_model(f"local-dir:{args.mega}", pretrained=True, num_classes=0).eval().to(device)

            def infer(batch):
                with torch.inference_mode():
                    return model(torch.from_numpy(batch).to(device)).float().cpu().numpy()

        batches = []
        for offset in range(0, len(photos), args.batch_size):
            batch = photos[offset:offset + args.batch_size]
            pixels = np.stack([prepare_pixels(input_image(root, photo.path), size) for photo in batch])
            features = infer(pixels)
            if features.ndim != 2 or features.shape[0] != len(batch):
                raise ValueError(f"{name} vrátil neplatný tvar {features.shape}")
            batches.append(features)
            if (offset // args.batch_size) % 25 == 0:
                print(f"{name}: {min(offset+len(batch), len(photos))}/{len(photos)}", flush=True)
        embeddings[name] = unit_vectors(np.concatenate(batches))
        save_npz(cache, signature=key, image_ids=np.asarray([photo.image_id for photo in photos]),
                 features=embeddings[name])
        del infer
        if name == "mega":
            del model
    return embeddings, image_signature

def nearest(scores, k):
    scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    return np.argsort(-scores, axis=1, kind="stable")[:, :min(k, len(scores) - 1)]

def reciprocal_similarity(cosine, k):
    adjacent = np.zeros(cosine.shape, dtype=bool)
    ns = nearest(cosine, k)
    adjacent[np.arange(len(cosine))[:, None], ns] = True
    shared = adjacent & adjacent.T
    np.fill_diagonal(shared, True)
    shared = shared.astype(np.float32)
    intersection = shared @ shared.T
    sizes = shared.sum(axis=1)
    return intersection / (sizes[:, None] + sizes[None, :] - intersection)

def candidate_pairs(groups, embeddings, top_k=100, reciprocal_k=20):
    pairs, features = [], []
    for (split, view), indices in sorted(groups.items()):
        if len(indices) < 2:
            continue
        a = embeddings["miewid"][indices]
        b = embeddings["mega"][indices]
        miewid, mega = a @ a.T, b @ b.T
        reciprocal = reciprocal_similarity(miewid, reciprocal_k)
        selection = set()
        for i, neighbors in enumerate(nearest(miewid, top_k)):
            selection.update((min(i, j), max(i, j)) for j in neighbors)
        for i, j in sorted(selection):
            pairs.append((indices[i], indices[j], split, view))
            features.append((miewid[i, j], mega[i, j], reciprocal[i, j]))
    return pairs, np.asarray(features, dtype=np.float32).reshape(-1, len(GLOBAL_FIELDS))

def extract_local(photo, root, extractor, torch, device):
    rgb = np.asarray(input_image(root, photo.path))
    height, width = rgb.shape[:2]
    if max(height, width) > 768:
        scale = 768 / max(height, width)
        rgb = cv2.resize(rgb, (max(8, round(width * scale)), max(8, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    if min(rgb.shape[:2]) < 8:
        return None
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        features = extractor.extract(tensor.div(255), resize=None)
        if features["keypoints"].shape[1] < 4:
            return None
        return {key: features[key].cpu() for key in ("keypoints", "descriptors", "image_size")}

def local_matches(a, b, matcher, torch, device):
    if a is None or b is None:
        return np.empty((0, 2), dtype=int), np.empty(0)
    with torch.inference_mode():
        result = matcher({"image0": {key: value.to(device) for key, value in a.items()},
                          "image1": {key: value.to(device) for key, value in b.items()}})
        return result["matches"][0].cpu().numpy(), result["scores"][0].cpu().numpy()

def local_geometry_counts(a, b, matches):
    if len(matches) < 4:
        return len(matches), 0
    points_a = a["keypoints"][0].numpy()[matches[:, 0]]
    points_b = b["keypoints"][0].numpy()[matches[:, 1]]
    transform, inliers = cv2.findHomography(points_a, points_b, cv2.RANSAC, 4.0)
    count = int(inliers.sum()) if transform is not None and inliers is not None else 0
    return len(matches), count

def local_counts(a, b, matcher, torch, device, min_score):
    matches, scores = local_matches(a, b, matcher, torch, device)
    return local_geometry_counts(a, b, matches[scores >= min_score])

def local_features(root, photos, pairs, args, torch, device, image_signature):
    import lightglue

    extractors = {"disk": lightglue.DISK, "aliked": lightglue.ALIKED, "superpoint": lightglue.SuperPoint}
    lightglue_version = version("lightglue")
    torch.hub.set_dir(str(CHECKPOINTS / "torch_hub"))
    all_features = []
    for name in METHODS:
        signature = fingerprint(["local-1", name, lightglue_version, image_signature, pairs, args.keypoints,
                                 THRESHOLDS[name], str(device)])
        cache = args.output / f"pairs_{name}.npz"
        counts = np.full((len(pairs), 2), -1, dtype=np.int32)
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as data:
                if data["signature"].item() == signature:
                    counts = data["counts"]
        pending = np.flatnonzero(counts[:, 0] < 0)
        if pending.size:
            extractor = extractors[name](max_num_keypoints=args.keypoints).eval().to(device)
            matcher = lightglue.LightGlue(features=name).eval().to(device)
            descriptors = {}
            for done, position in enumerate(pending, 1):
                a, b, _, _ = pairs[position]
                for index in (a, b):
                    if index not in descriptors:
                        descriptors[index] = extract_local(photos[index], root, extractor, torch, device)
                counts[position] = local_counts(descriptors[a], descriptors[b], matcher, torch, device,
                                                THRESHOLDS[name])
                if done % 500 == 0:
                    save_npz(cache, signature=signature, counts=counts)
                    print(f"{name}: {done}/{len(pending)} nových dvojic", flush=True)
            save_npz(cache, signature=signature, counts=counts)
            del extractor, matcher, descriptors
        print(f"{name}: skóre pro {len(pairs)} dvojic.", flush=True)
        all_features.append(counts)
    names = [f"{name}_{feature}" for name in METHODS for feature in ("strong", "inliers")]
    return names, np.concatenate(all_features, axis=1)

def ratio(matcher, first, second):
    accepted = {}
    for pair in matcher.knnMatch(first, second, k=2):
        if len(pair) == 2 and pair[0].distance < 0.83 * pair[1].distance:
            accepted[pair[0].queryIdx] = pair[0].trainIdx
    return accepted

def descriptors(gray, mask=None):
    if not hasattr(worker, "detector"):
        worker.detector = cv2.SIFT_create(nfeatures=160, contrastThreshold=0.015)
    points, vectors = worker.detector.detectAndCompute(gray, mask)
    if vectors is None or len(points) < 2:
        return None
    vectors = vectors[:160]
    vectors = np.sqrt(vectors / np.maximum(vectors.sum(axis=1, keepdims=True), 1e-8))
    return np.float32([point.pt for point in points[:160]]), vectors

def head_region(root, photo):
    image = input_image(root, photo.path)
    image.thumbnail((512, 512))
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    foreground = gray > 16
    ys, xs = np.nonzero(foreground)
    if len(xs) < 16 or min(gray.shape) < 8:
        return rgb, gray, None, None

    # Align the silhouette's main axis. The thicker end is the head candidate.
    coords = np.column_stack((xs, ys))
    center = coords.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(coords.T))
    axis = axes[:, -1]
    along = (coords - center) @ axis
    across = (coords - center) @ axes[:, 0]
    lo, hi = np.quantile(along, (0.02, 0.98))
    length = hi - lo
    if length <= 0:
        return rgb, gray, None, None
    position = (along - lo) / length
    left = across[(position >= .04) & (position <= .20)]
    right = across[(position >= .80) & (position <= .96)]
    head_fraction = .30 if photo.view == "top" else .45
    head_mask = None
    if len(left) and len(right):
        widths = [np.diff(np.quantile(end, (.1, .9)))[0] for end in (left, right)]
        end = position <= head_fraction if widths[0] >= widths[1] else position >= 1 - head_fraction
        head_mask = np.zeros_like(gray)
        head_mask[ys[end], xs[end]] = 255
    geometry = center, axes, (lo + hi) / 2, length, len(xs)
    return rgb, gray, head_mask, geometry

def regions(root, photo):
    rgb, gray, head_mask, geometry = head_region(root, photo)
    if geometry is None:
        return None, None
    head = descriptors(gray, head_mask) if head_mask is not None else None
    yellow = yellow_spots(rgb)
    return head, descriptors(yellow)

def match(first, second):
    if first is None or second is None:
        return 0, 0
    if not hasattr(worker, "matcher"):
        worker.matcher = cv2.BFMatcher(cv2.NORM_L2)
    a, da = first
    b, db = second
    forward = ratio(worker.matcher, da, db)
    backward = ratio(worker.matcher, db, da)
    mutual = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    if len(mutual) < 4:
        return len(mutual), 0
    ia, ib = np.asarray(mutual).T
    _, inliers = cv2.findHomography(a[ia], b[ib], cv2.RANSAC, 3.0)
    return len(mutual), int(inliers.sum()) if inliers is not None else 0

def roi_counts(root, photos, pairs, workers):
    used = sorted({index for a, b, _, _ in pairs for index in (a, b)})

    def score(pair):
        a, b, _, _ = pair
        return (*match(features[a][0], features[b][0]), *match(features[a][1], features[b][1]))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        features = dict(zip(used, executor.map(
            lambda i: regions(root, photos[i]), used)))
        print(f"Hlava a skvrny: připraveno {len(features)} snímků.", flush=True)
        return np.asarray(list(executor.map(score, pairs)), dtype=np.float32)

def export(labels, path):
    metadata = {r["image_id"]: r["dataset"] for r in read_csv(RAW / "metadata.csv")
                if r["split"] == "test"}
    ids = [row["image_id"] for row in read_csv(RAW / "sample_submission.csv")]
    expected = {key for key, dataset in metadata.items() if dataset == DATASET}
    if len(ids) != 2409 or len(metadata) != len(ids) or set(ids) != set(metadata):
        raise ValueError("Invalid sample submission")
    if len(expected) != 689 or set(labels) != expected or not all(labels.values()):
        raise ValueError("Incomplete salamander predictions")
    with NamedTemporaryFile("w", dir=path.parent, newline="", delete=False) as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "cluster"])
        for key in ids:
            writer.writerow([key, labels.get(key, f"cluster_{metadata[key]}_1")])
    Path(stream.name).replace(path)
    print(f"Uloženo {path} (2409 řádků, 689 mloků, {len(set(labels.values()))} klastrů mloků)")

def cached_inputs(folder, photos, groups):
    signature = image_fingerprint(SOURCE, photos)
    embeddings = {}
    for name in ("miewid", "mega"):
        with np.load(folder / f"embedding_{name}.npz") as data:
            if list(data["image_ids"]) != [p.image_id for p in photos]:
                raise ValueError(f"{name}: jiné pořadí obrázků")
            embeddings[name] = data["features"]
    pairs, global_values = candidate_pairs(groups, embeddings)
    blocks = [global_values]
    for name in METHODS:
        key = fingerprint(["local-1", name, version("lightglue"), signature, pairs, 512,
                           THRESHOLDS[name], "cuda"])
        with np.load(folder / f"pairs_{name}.npz") as data:
            if data["signature"].item() != key or (data["counts"] < 0).any():
                raise ValueError(f"{name}: neúplná nebo neodpovídající cache")
            blocks.append(data["counts"])
    with np.load(folder / "roi.npz") as data:
        if data["signature"].item() != fingerprint([signature, pairs, "roi-v1"]):
            raise ValueError("ROI cache neodpovídá dvojicím")
        blocks.append(data["features"])
    rows = [{"image_id_a": photos[a].image_id, "image_id_b": photos[b].image_id}
            for a, b, _, _ in pairs]
    blocks.append(elapsed_days(SOURCE, rows))
    train = np.array([s == "train" for _, _, s, _ in pairs])
    truth = np.array([int(s == "train" and photos[a].identity == photos[b].identity)
                      for a, b, s, _ in pairs])
    return photos, groups, pairs, np.column_stack(blocks), train, truth

def predict(ids):
    photos = load_photos(SOURCE)
    return classify(*cached_inputs(OUTPUT, photos, partition(photos, 42)))


def gpu_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Run a small GPU test without exporting CSV")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.workers) < 1:
        parser.error("Batch size and workers must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA není dostupná. Použij prostředí mpv a GPU.")
    device = torch.device("cuda")
    cv2.setNumThreads(1)
    args.output = OUTPUT / "smoke" if args.smoke else OUTPUT
    args.output.mkdir(parents=True, exist_ok=True)
    args.miewid = CHECKPOINTS / "miewid_salamander/model.safetensors"
    args.mega = CHECKPOINTS / "megadescriptor_salamander"
    args.keypoints = 512
    photos = load_photos(SOURCE)
    groups = partition(photos, 42)
    if args.smoke:
        subset = []
        small = {}
        for split in ("train", "test"):
            sample = groups[split, "top"][:6]
            small[split, "top"] = list(range(len(subset), len(subset) + len(sample)))
            subset.extend(photos[i] for i in sample)
        photos, groups = subset, small
    print(f"MPV/final: {len(photos)} snímků, výstup {args.output}", flush=True)
    embeddings, signature = encode_globals(SOURCE, photos, args, device, torch)
    pairs, global_values = candidate_pairs(groups, embeddings)
    print(f"Počet dvojic: {len(pairs)}", flush=True)
    _, local_values = local_features(SOURCE, photos, pairs, args, torch, device, signature)
    roi_file = args.output / "roi.npz"
    key = fingerprint([signature, pairs, "roi-v1"])
    regions_data = None
    if roi_file.exists():
        with np.load(roi_file) as data:
            if data["signature"].item() == key:
                regions_data = data["features"]
    if regions_data is None:
        regions_data = roi_counts(SOURCE, photos, pairs, args.workers)
        save_npz(roi_file, signature=key, features=regions_data)
    dates = elapsed_days(SOURCE, [{"image_id_a": photos[a].image_id, "image_id_b": photos[b].image_id}
                                  for a, b, _, _ in pairs])
    features = np.column_stack((global_values, local_values, regions_data, dates))
    train = np.array([split == "train" for _, _, split, _ in pairs])
    truth = np.array([int(split == "train" and photos[a].identity == photos[b].identity)
                      for a, b, split, _ in pairs])
    if len(np.unique(truth[train])) != 2:
        raise ValueError("Missing positive or negative training samples")
    labels = classify(photos, groups, pairs, features, train, truth)
    if args.smoke:
        print(f"GPU test OK: {len(labels)} predictions, no submission written.")
        return
    export(labels, OUTPUT / "submission_salamander_mpv_final.csv")

if __name__ == "__main__":
    gpu_main()
