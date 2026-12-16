"""Prepare lizard match proposals and cluster strong automatic matches."""
import csv
from pathlib import Path

from utils import CHECKPOINTS, DATASETS, RAW, numbered, read_csv

DATASET = "TexasHornedLizards"


def predict_fresh(ids):
    """Cluster conservative automatic matches from DINOv2 and RootSIFT."""
    work = DATASETS / "lizard_pipeline"
    review = work / "review.csv"
    if not review.is_file():
        main()
    parent = {key: key for key in ids}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in read_csv(review):
        a, b = row["image_id_a"], row["image_id_b"]
        if (a in parent and b in parent and float(row["cosine_mean"]) >= .85
                and int(row["inliers"]) >= 20 and float(row["inlier_ratio"]) >= .45):
            parent[find(b)] = find(a)
    return numbered(DATASET, ids, (find(key) for key in ids))


def test_rows():
    rows = [row for row in read_csv(RAW / "metadata.csv")
            if row["dataset"] == DATASET and row["split"] == "test"]
    rows.sort(key=lambda row: int(row["image_id"]))
    if len(rows) != 274 or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Expected 274 distinct lizard test images")
    return rows


def views(row, segmented, belly_dir=None, belly_paths=None):
    """Return the segmented image and its central belly crop."""
    import numpy as np
    from PIL import Image

    path = segmented / row["path"]
    with Image.open(path) as source:
        full = source.convert("RGB")
    pixels = np.asarray(full)
    mask = pixels.max(axis=2) > 5
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError(f"Empty lizard mask: {path}")
    top, bottom = int(ys.min()), int(ys.max()) + 1
    body_height = bottom - top
    start = top + round(.18 * body_height)
    stop = min(bottom, top + round(.72 * body_height))
    stripe = mask[start:stop]
    _, stripe_x = np.nonzero(stripe)
    if len(stripe_x) == 0:
        raise ValueError(f"Empty belly band: {path}")
    left, right = int(stripe_x.min()), int(stripe_x.max()) + 1
    margin = max(1, round(.02 * (right - left)))
    belly = full.crop((max(0, left - margin), start,
                       min(full.width, right + margin), stop))
    if belly_paths and row["image_id"] in belly_paths:
        candidate = belly_dir / belly_paths[row["image_id"]]
        if candidate.is_file():
            with Image.open(candidate) as source:
                belly = source.convert("RGB")
    return full, belly


def model_pixels(image, size):
    """Square padding, ImageNet normalization and NCHW layout for DINOv2."""
    import numpy as np
    from PIL import Image, ImageOps

    fitted = ImageOps.contain(image, (size, size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / 255
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    return ((pixels - mean) / std).transpose(2, 0, 1)[None]


def compute_embeddings(rows, segmented, belly_dir, belly_paths, checkpoint, output):
    import numpy as np
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("DINOv2 extraction requires onnxruntime in this Python environment") from exc

    session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
    input_info = session.get_inputs()[0]
    size = input_info.shape[-1] if isinstance(input_info.shape[-1], int) else 224
    vectors = {"full": [], "belly": []}
    for index, row in enumerate(rows, 1):
        for name, image in zip(("full", "belly"), views(row, segmented, belly_dir, belly_paths)):
            outputs = session.run(None, {input_info.name: model_pixels(image, size)})
            pooled = next((value[0] for value in outputs if value.ndim == 2), None)
            if pooled is None:
                pooled = next((value[0, 0] for value in outputs if value.ndim == 3), None)
            if pooled is None or pooled.shape != (384,):
                raise ValueError("Unexpected DINOv2 ONNX output shape")
            vector = pooled.astype(np.float32)
            vectors[name].append(vector / max(np.linalg.norm(vector), 1e-12))
        if index % 25 == 0 or index == len(rows):
            print(f"DINOv2: {index}/{len(rows)} images", flush=True)
    np.savez_compressed(output, image_ids=np.array([r["image_id"] for r in rows]),
                        full=np.stack(vectors["full"]), belly=np.stack(vectors["belly"]))


def proposal_rows(embeddings, ids, top_k):
    import numpy as np

    full, belly = (embeddings[name].astype(np.float32) for name in ("full", "belly"))
    if full.shape != belly.shape or full.shape[0] != len(ids):
        raise ValueError("Embedding cache does not match the lizard images")
    full /= np.maximum(np.linalg.norm(full, axis=1, keepdims=True), 1e-12)
    belly /= np.maximum(np.linalg.norm(belly, axis=1, keepdims=True), 1e-12)
    full_scores, belly_scores = full @ full.T, belly @ belly.T
    scores = (full_scores + belly_scores) / 2
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    rank = np.argsort(order, axis=1, kind="stable") + 1
    chosen = {tuple(sorted((i, int(j)))) for i, neighbors in enumerate(order[:, :top_k])
              for j in neighbors}
    result = []
    for i, j in sorted(chosen, key=lambda pair: (-scores[pair], pair)):
        result.append({"image_id_a": ids[i], "image_id_b": ids[j],
                       "cosine_full": float(full_scores[i, j]),
                       "cosine_belly": float(belly_scores[i, j]),
                       "cosine_mean": float(scores[i, j]),
                       "rank_a_to_b": int(rank[i, j]), "rank_b_to_a": int(rank[j, i])})
    return result


def local_features(image):
    import cv2
    import numpy as np
    from PIL import ImageOps

    fitted = ImageOps.contain(image, (768, 768))
    rgb = np.asarray(fitted)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    mask = np.uint8(rgb.max(axis=2) > 5) * 255
    keypoints, descriptors = cv2.SIFT_create(nfeatures=1500).detectAndCompute(gray, mask)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    descriptors = descriptors.astype(np.float32)
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
    return (np.array([point.pt for point in keypoints], dtype=np.float32),
            np.sqrt(descriptors))


def local_score(left, right):
    import cv2
    import numpy as np

    points_a, desc_a = left
    points_b, desc_b = right
    if min(len(desc_a), len(desc_b)) < 2:
        return 0, 0.0, 0
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def good(first, second):
        return {match.queryIdx: match.trainIdx
                for row in matcher.knnMatch(first, second, k=2) if len(row) == 2
                for match, alternative in [row] if match.distance < .75 * alternative.distance}

    forward, backward = good(desc_a, desc_b), good(desc_b, desc_a)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    if len(pairs) < 4:
        return 0, 0.0, len(pairs)
    source = np.float32([points_a[a] for a, _ in pairs]).reshape(-1, 1, 2)
    target = np.float32([points_b[b] for _, b in pairs]).reshape(-1, 1, 2)
    _, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
    count = int(inliers.sum()) if inliers is not None else 0
    return count, count / len(pairs), len(pairs)


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(segmented, belly_dir, work_dir, checkpoint, embeddings_path, top_k,
            limit_pairs):
    import numpy as np

    rows = test_rows()
    ids = [row["image_id"] for row in rows]
    image_paths = {row["image_id"]: row["path"] for row in rows}
    review_path = work_dir / "review.csv"
    if review_path.exists():
        raise FileExistsError(f"Review already exists; move or rename it before a new run: {review_path}")
    crop_index = belly_dir / "crops.csv"
    belly_paths = ({row["image_id"]: row["path"] for row in read_csv(crop_index)}
                   if crop_index.is_file() else {})
    work_dir.mkdir(parents=True, exist_ok=True)
    if embeddings_path is None:
        embeddings_path = work_dir / "embeddings.npz"
        if not embeddings_path.is_file():
            compute_embeddings(rows, segmented, belly_dir, belly_paths, checkpoint, embeddings_path)
    with np.load(embeddings_path) as cache:
        if list(cache["image_ids"].astype(str)) != ids:
            raise ValueError("Embedding cache has different image IDs or order")
        proposals = proposal_rows(cache, ids, top_k)
    if limit_pairs is not None:
        proposals = proposals[:limit_pairs]
    write_rows(work_dir / "proposals.csv", proposals)
    needed = {key for row in proposals for key in (row["image_id_a"], row["image_id_b"])}
    features = {}
    for row in rows:
        if row["image_id"] in needed:
            features[row["image_id"]] = tuple(
                local_features(image) for image in views(row, segmented, belly_dir, belly_paths))
    review = []
    for index, row in enumerate(proposals, 1):
        a, b = features[row["image_id_a"]], features[row["image_id_b"]]
        choices = [(local_score(a[i], b[j]), name) for i, j, name in
                   ((0, 0, "full/full"), (1, 1, "belly/belly"),
                    (0, 1, "full/belly"), (1, 0, "belly/full"))]
        (inliers, ratio, matches), best_view = max(choices, key=lambda item: item[0])
        review.append({**row, "mutual_matches": matches, "inliers": inliers,
                       "inlier_ratio": ratio, "best_view": best_view,
                       "image_path_a": str(segmented / image_paths[row["image_id_a"]]),
                       "image_path_b": str(segmented / image_paths[row["image_id_b"]])})
        if index % 100 == 0 or index == len(proposals):
            print(f"RootSIFT: {index}/{len(proposals)} candidate pairs", flush=True)
    write_rows(review_path, review)
    print(f"Saved {len(review)} scored pairs in {review_path}.")


def main():
    review = DATASETS / "lizard_pipeline/review.csv"
    if review.is_file():
        print(f"Existing review preserved: {review}")
        return
    saved = DATASETS / "lizard_embeddings_v2/embeddings.npz"
    segmented = DATASETS / "segmented_mpv_final"
    prepare(segmented if (segmented / "metadata.csv").is_file() else RAW,
            DATASETS / "lizard_bellies",
            DATASETS / "lizard_pipeline",
            CHECKPOINTS / "dinov2_lizard/onnx/model.onnx",
            saved if saved.is_file() else None,
            top_k=5, limit_pairs=None)


if __name__ == "__main__":
    main()
