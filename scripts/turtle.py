"""Turtle embeddings, ALIKED local verification, and clustering."""
import hashlib
import json
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from utils import CHECKPOINTS, DATASETS, RAW, RESULTS, extract_embeddings, image_root, read_csv

DATASET = "SeaTurtleID2022"


def local_evidence(pairs, paths):
    """Compute ALIKED/LightGlue inlier evidence only for proposed cluster merges."""
    import cv2
    import torch
    from PIL import Image, ImageOps
    from lightglue import ALIKED, LightGlue

    ordered = np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)
    if not len(ordered):
        return {}
    signature = hashlib.sha256(json.dumps([
        "turtle-aliked-v1", ordered.tolist(),
        [(key, str(paths[key]), paths[key].stat().st_size, paths[key].stat().st_mtime_ns)
         for key in sorted({int(i) for i in ordered.ravel()})],
    ]).encode()).hexdigest()
    cache = DATASETS / "turtle_pipeline/local_pairs.npz"
    if cache.is_file():
        with np.load(cache) as data:
            if data["signature"].item() == signature:
                return dict(zip(map(tuple, data["pairs"]), data["stats"], strict=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.hub.set_dir(str(CHECKPOINTS / "torch_hub"))
    extractor = ALIKED(max_num_keypoints=256).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)
    features = {}
    for key in sorted({int(i) for i in ordered.ravel()}):
        with Image.open(paths[key]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.contain(image, (384, 384), Image.Resampling.BICUBIC)
        rgb = np.asarray(image).transpose(2, 0, 1).copy()
        tensor = torch.from_numpy(rgb).float().div_(255).to(device)
        with torch.inference_mode():
            descriptor = extractor.extract(tensor, resize=None)
        features[key] = {name: value for name, value in descriptor.items()
                         if name in {"keypoints", "descriptors", "image_size"}}
    stats = []
    for index, (a, b) in enumerate(ordered, 1):
        left, right = features[int(a)], features[int(b)]
        if min(left["keypoints"].shape[1], right["keypoints"].shape[1]) < 4:
            stats.append((0, 0.0))
            continue
        with torch.inference_mode():
            result = matcher({"image0": left, "image1": right})
        matched = result["matches"][0][result["scores"][0] > .8].cpu().numpy()
        if len(matched) < 4:
            stats.append((0, 0.0))
            continue
        source = left["keypoints"][0, matched[:, 0]].cpu().numpy()
        target = right["keypoints"][0, matched[:, 1]].cpu().numpy()
        transform, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
        inliers = int(mask.sum()) if transform is not None and mask is not None else 0
        stats.append((inliers, inliers / len(matched)))
        if index % 100 == 0 or index == len(ordered):
            print(f"Turtle ALIKED: {index}/{len(ordered)}", flush=True)
    values = np.asarray(stats, dtype=np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, signature=signature, pairs=ordered, stats=values)
    temporary.replace(cache)
    return dict(zip(map(tuple, ordered), values, strict=True))


def prepare_embeddings():
    """Compute and store the two global models used by the turtle pipeline."""
    rows = [r for r in read_csv(RAW / "metadata.csv")
            if r["dataset"] == DATASET and r["split"] == "test"]
    folder = DATASETS / "turtle_pipeline"
    miewid = extract_embeddings(rows, CHECKPOINTS / "miewid_turtle",
                                folder / "miewid.npz", "miewid", 440, batch_size=4)
    mega = extract_embeddings(rows, CHECKPOINTS / "megadescriptor_turtle",
                              folder / "mega.npz", "mega", 440, batch_size=1)
    features = np.concatenate((miewid * np.sqrt(.75), mega * np.sqrt(.25)), axis=1)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "features.npz",
                        ids=np.asarray([r["image_id"] for r in rows]), features=features)
    return features


def make_proposals(labels, similarity, orientation, ids):
    groups = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    pairs = {}
    for a, members in groups.items():
        possibilities = []
        for b, rows in groups.items():
            if a == b:
                continue
            cross = similarity[np.ix_(members, rows)]
            score = float(cross.mean())
            possibilities.append((score, int(b)))
        for score, b in sorted(possibilities, reverse=True)[:4]:
            pairs[tuple(sorted((int(a), b)))] = score
    proposals = []
    for (a, b), score in sorted(pairs.items()):
        left, right = groups[a], groups[b]
        cross = similarity[np.ix_(left, right)]
        same = ((orientation[left, None] == orientation[right])
                & (orientation[left, None] != "unknown"))
        # Prefer comparable views; the second match must use two different images.
        order = np.argsort(-(cross + same*.25).ravel(), kind="stable")
        used = set()
        tested = []
        for i, j in zip(*np.unravel_index(order, cross.shape)):
            first, second = int(ids[left[i]]), int(ids[right[j]])
            if first in used or second in used:
                continue
            used.update((first, second))
            tested.append(tuple(sorted((first, second))))
            if len(tested) == 2:
                break
        proposals.append((a, b, score, tested))
    return proposals


def refine(labels, proposals, stats, min_similarity):
    chosen = []
    for a, b, similarity, pairs in proposals:
        if similarity < min_similarity:
            continue
        counts = [stats[p][0] for p in pairs if stats[p][1] >= .35 and stats[p][0] >= 8]
        if counts:
            chosen.append((max(counts), similarity, a, b))
    result = labels.copy()
    used = set()
    for _, _, a, b in sorted(chosen, reverse=True):
        if a not in used and b not in used:
            result[labels == b] = a
            used.update((a, b))
    return result, len(used)//2


def unknown_assignments(labels, orientation, similarity, top):
    groups, counts = np.unique(labels, return_counts=True)
    targets = groups[counts >= 3]
    singletons = groups[counts == 1]
    selected = np.flatnonzero((orientation == "unknown") & np.isin(labels, singletons))
    if len(targets) < 2 or not len(selected):
        return []
    columns = []
    for target in targets:
        values = similarity[np.ix_(selected, np.flatnonzero(labels == target))]
        columns.append(np.sort(values, axis=1)[:, -top:].mean(axis=1))
    scores = np.column_stack(columns)
    best, second = np.argsort(scores, axis=1)[:, -2:][:, ::-1].T
    return [(i, targets[a], scores[row, a], scores[row, a]-scores[row, b])
            for row, (i, a, b) in enumerate(zip(selected, best, second))]


def attach_unknown(labels, assignments, cutoff, min_margin):
    refined = labels.copy()
    count = 0
    for index, target, score, margin in assignments:
        if score >= cutoff and margin >= min_margin:
            refined[index] = target
            count += 1
    return refined, count


def predict(ids):
    folder = RESULTS / "turtle_predicted_views"
    views = {int(r["image_id"]): r["orientation"] for r in read_csv(folder / "test_views.csv")}
    with np.load(folder / "features.npz") as cache:
        keys = cache["ids"]
        distances = pdist(cache["features"], metric="cosine")
        stats = dict(zip(map(tuple, cache["pairs"]), cache["stats"], strict=True))
    similarity = 1 - squareform(distances)
    labels = fcluster(linkage(distances, method="average"), .73, criterion="distance")
    proposals = make_proposals(labels, similarity, np.array([views[i] for i in keys]), keys)
    intermediate, _ = refine(labels, proposals, stats, .15)
    # The original metadata has no test views. Predictions only rank local comparisons.
    unknown = np.full(len(keys), "unknown")
    options = unknown_assignments(intermediate, unknown, similarity, top=1)
    final, _ = attach_unknown(intermediate, options, .20, .025)
    return {str(i): f"cluster_{DATASET}_{label}" for i, label in zip(keys, final, strict=True)}


def predict_fresh(ids):
    """Cluster new fused embeddings and verify proposed merges with ALIKED."""
    cache = DATASETS / "turtle_pipeline/features.npz"
    prepare_embeddings()
    with np.load(cache) as data:
        keys = data["ids"].astype(str)
        features = data["features"]
    if set(keys) != set(ids):
        raise ValueError("Turtle embedding IDs do not match test metadata")
    distances = pdist(features, metric="cosine")
    labels = fcluster(linkage(distances, method="average"), .73, criterion="distance")
    orientation = np.full(len(keys), "unknown")
    proposals = make_proposals(labels, 1 - squareform(distances), orientation, keys)
    rows = {r["image_id"]: r for r in read_csv(RAW / "metadata.csv")
            if r["dataset"] == DATASET and r["split"] == "test"}
    paths = {int(key): image_root() / rows[key]["path"] for key in keys}
    pairs = {pair for _, _, _, group in proposals for pair in group}
    stats = local_evidence(pairs, paths)
    merged, _ = refine(labels, proposals, stats, .15)
    options = unknown_assignments(merged, orientation, 1 - squareform(distances), top=1)
    final, _ = attach_unknown(merged, options, .20, .025)
    return {image_id: f"cluster_{DATASET}_{label}" for image_id, label in zip(keys, final)}


if __name__ == "__main__":
    prepare_embeddings()
