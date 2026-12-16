"""Export masek a segmentovaných snímků pro AnimalCLEF 2026."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
from utils import CHECKPOINTS, DATASETS as DATASETS_DIR, RAW


DATASETS = ("LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards")
CORNERS = [(0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)]
EDGE_POINTS = CORNERS + [(0.05, 0.50), (0.95, 0.50)]


class Sam3:
    def __init__(self, checkpoint, confidence):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if not torch.cuda.is_available():
            raise SystemExit("Bodová a textová segmentace vyžaduje dostupné CUDA.")
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("Tento běh SAM 3 vyžaduje GPU s podporou BF16.")
        self.torch = torch
        self.model = build_sam3_image_model(
            device="cuda", checkpoint_path=str(checkpoint),
            load_from_HF=False, enable_inst_interactivity=True,
        )
        self.processor = Sam3Processor(self.model, confidence_threshold=confidence)

    def point_mask(self, image, points, labels):
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.processor.set_image(image)
            masks, scores, _ = self.model.predict_inst(
                state, point_coords=points, point_labels=labels, multimask_output=True,
            )
        index = int(np.argmax(scores))
        return masks[index].astype(bool), float(scores[index])

    def turtle_mask(self, image):
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.processor.set_image(image)
            for prompt in ("sea turtle head", "sea turtle"):
                result = self.processor.set_text_prompt(state=state, prompt=prompt)
                for index in result["scores"].argsort(descending=True).tolist():
                    mask = result["masks"][index].reshape(image.height, image.width)
                    if mask.any():
                        return mask.cpu().numpy().astype(bool), prompt, float(result["scores"][index])
        return None, "turtle_no_detection", None


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count <= 1:
        return mask.astype(bool)
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def yellow_spots(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, (15, 65, 60), (38, 255, 255))


def spot_points(yellow):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(yellow)
    points = []
    border = np.array([yellow.shape[1], yellow.shape[0]]) * 0.08
    candidates = sorted(range(1, count), key=lambda label: -stats[label, cv2.CC_STAT_AREA])
    for label in candidates[:20]:
        x, y, width, height, area = stats[label]
        if area < 4:
            break
        if not np.all((centers[label] >= border) & (centers[label] < yellow.shape[::-1] - border)):
            continue
        ys, xs = np.nonzero(labels[y:y + height, x:x + width] == label)
        pixels = np.column_stack((xs + x, ys + y))
        nearest = np.argmin(((pixels - centers[label]) ** 2).sum(axis=1))
        points.append(pixels[nearest])
        if len(points) == 6:
            break
    return points


def salamander_fallback(rgb):
    height, width = rgb.shape[:2]
    scale = min(1.0, 768 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    border = np.concatenate((bright[0], bright[-1], bright[:, 0], bright[:, -1]))
    foreground = cv2.bitwise_not(bright) if np.count_nonzero(border) > border.size / 2 else bright
    yellow = yellow_spots(small)
    combined = cv2.bitwise_or(foreground, yellow)
    diameter = max(3, (min(size) // 40) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    mask = largest_component(cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel))
    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def point_prompts(size, positive, spots=()):
    scale = np.asarray(size, dtype=np.float32) - 1
    foreground = np.asarray([*(np.asarray(positive) * scale), *spots], dtype=np.float32)
    background = np.asarray(EDGE_POINTS, dtype=np.float32) * scale
    labels = np.array([1] * len(foreground) + [0] * len(background), dtype=np.int32)
    return np.concatenate((foreground, background)), labels


def segment(dataset, image, sam, min_salamander):
    rgb = np.asarray(image)
    if dataset == "LynxID2025":
        return np.any(rgb > 5, axis=2), "rgb_gt_5", None
    if dataset == "SeaTurtleID2022":
        return sam.turtle_mask(image)

    if dataset == "TexasHornedLizards":
        points, labels = point_prompts(image.size, [(0.43, 0.43), (0.57, 0.43),
                                                     (0.43, 0.57), (0.57, 0.57)])
        mask, score = sam.point_mask(image, points, labels)
        return largest_component(mask), "sam3_body", score

    points, labels = point_prompts(image.size, [(0.50, 0.50)], spot_points(yellow_spots(rgb)))
    mask, score = sam.point_mask(image, points, labels)
    if mask.mean() < min_salamander:
        return salamander_fallback(rgb), "hsv_otsu", score
    return mask, "sam3_points", score


def export_image(row, raw, output, sam, args):
    relative = Path(row["path"])
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:2] != ("images", row["dataset"]):
        raise ValueError(f"Neplatná cesta v metadatech: {relative}")
    source, target = raw / relative, output / relative
    mask, method, score = None, "turtle_original", None
    image = None
    if row["dataset"] != "SeaTurtleID2022" or args.turtle_sam:
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        mask, method, score = segment(row["dataset"], image, sam, args.min_salamander_area)

    mask_path = None
    coverage = float(mask.mean()) if mask is not None else None
    target.parent.mkdir(parents=True, exist_ok=True)
    if mask is None or coverage == 0:
        shutil.copyfile(source, target)
        status = "original" if method == "turtle_original" else "no_mask"
    else:
        mask_path = Path("masks", *relative.parts[1:-1], relative.name + ".png")
        (output / mask_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / mask_path)
        pixels = np.where(mask[:, :, None], np.asarray(image), np.uint8(0))
        options = {"quality": 95, "subsampling": 0} if target.suffix.lower() in {".jpg", ".jpeg"} else {}
        Image.fromarray(pixels).save(target, **options)
        status = "segmented"

    return {"image_id": row["image_id"], "dataset": row["dataset"], "path": row["path"],
            "split": row["split"], "status": status, "method": method, "score": score,
            "coverage": coverage, "mask": mask_path.as_posix() if mask_path else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=DATASETS_DIR / "segmented_mpv_final")
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Lze zadat opakovaně.")
    parser.add_argument("--split", choices=("train", "test"))
    parser.add_argument("--limit", type=int, help="Počet snímků na každou vybranou sadu.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS / "sam3_segmentation.pt",
                        help="Cesta k checkpointu SAM 3 .pt.")
    parser.add_argument("--turtle-sam", action="store_true")
    parser.add_argument("--turtle-confidence", type=float, default=0.5)
    parser.add_argument("--min-salamander-area", type=float, default=0.01)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit musí být kladný")
    if not 0 < args.min_salamander_area <= 1 or not 0 <= args.turtle_confidence < 1:
        parser.error("Neplatný práh plochy nebo pravděpodobnosti")

    raw, output = args.input.resolve(), args.output.resolve()
    if output.is_relative_to(raw) or output.exists():
        parser.error("--output musí být nová složka mimo vstupní dataset")
    with (raw / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames
    unknown = {row["dataset"] for row in rows} - set(DATASETS)
    if unknown:
        parser.error(f"Neznámé sady v metadatech: {sorted(unknown)}")
    selected = args.dataset or DATASETS
    by_dataset = {
        dataset: [row for row in rows if row["dataset"] == dataset
                  and (args.split is None or row["split"] == args.split)][:args.limit]
        for dataset in dict.fromkeys(selected)
    }
    active = {dataset for dataset, group in by_dataset.items() if group}
    if not active:
        parser.error("Výběr neobsahuje žádné snímky")

    sam = None
    if active.intersection(("SalamanderID2025", "TexasHornedLizards")) or (
        args.turtle_sam and "SeaTurtleID2022" in active
    ):
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f"Chybí checkpoint SAM 3: {checkpoint}. Viz README.md.")
        try:
            sam = Sam3(checkpoint, args.turtle_confidence)
        except ImportError as exc:
            parser.exit(1, f"Chybí závislost SAM 3: {exc}. Viz README.md.\n")

    output.mkdir(parents=True)
    successful = set()
    errors = 0
    with (output / "segmentation.jsonl").open("w", encoding="utf-8") as manifest:
        for dataset, group in by_dataset.items():
            for index, row in enumerate(group, start=1):
                try:
                    record = export_image(row, raw, output, sam, args)
                    successful.add(row["path"])
                except OSError as exc:
                    errors += 1
                    record = {"path": row["path"], "image_id": row["image_id"], "dataset": dataset,
                              "split": row["split"], "status": "error", "error": str(exc)}
                    print(f"{row['path']}: {exc}", file=sys.stderr)
                print(json.dumps(record, ensure_ascii=False), file=manifest, flush=True)
                if index == 1 or index % 100 == 0 or index == len(group):
                    print(f"{dataset}: {index}/{len(group)}", flush=True)

    with (output / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in rows if row["path"] in successful)
    print(f"Export: {output} ({len(successful)} snímků, chyb čtení/zápisu: {errors})")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
