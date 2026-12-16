"""Stage the external inputs for Google Drive without duplicating large files."""

import argparse
import csv
import os
from pathlib import Path

from utils import CHECKPOINTS, DATASETS, RAW, ROOT


REQUIRED = (
    (RAW, "metadata.csv"),
    (RAW, "sample_submission.csv"),
    (DATASETS / "segmented_mpv_final", "metadata.csv"),
    (CHECKPOINTS, "sam3_segmentation.pt"),
    (CHECKPOINTS, "dinov2_lizard/onnx/model.onnx"),
    (CHECKPOINTS, "miewid_salamander/model.safetensors"),
    (CHECKPOINTS, "megadescriptor_salamander/config.json"),
    (CHECKPOINTS, "megadescriptor_salamander/pytorch_model.bin"),
    (CHECKPOINTS, "miewid_lynx/miewid_lynx.pt"),
    (CHECKPOINTS, "miewid_turtle/model.safetensors"),
    (CHECKPOINTS, "megadescriptor_turtle/config.json"),
    (CHECKPOINTS, "megadescriptor_turtle/pytorch_model.bin"),
    (CHECKPOINTS, "torch_hub/checkpoints/disk_lightglue_v0-1_arxiv.pth"),
    (CHECKPOINTS, "torch_hub/checkpoints/aliked-n16.pth"),
    (CHECKPOINTS, "torch_hub/checkpoints/aliked_lightglue_v0-1_arxiv.pth"),
    (CHECKPOINTS, "torch_hub/checkpoints/superpoint_v1.pth"),
    (CHECKPOINTS, "torch_hub/checkpoints/superpoint_lightglue_v0-1_arxiv.pth"),
)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check_inputs():
    missing = [str(folder / name) for folder, name in REQUIRED if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    original = rows(RAW / "metadata.csv")
    segmented_root = DATASETS / "segmented_mpv_final"
    segmented = rows(segmented_root / "metadata.csv")
    sample = rows(RAW / "sample_submission.csv")
    original_ids = {row["image_id"] for row in original}
    segmented_ids = {row["image_id"] for row in segmented}
    test_ids = {row["image_id"] for row in original if row["split"] == "test"}
    submission_ids = {row["image_id"] for row in sample}
    if len(original_ids) != len(original) or original_ids != segmented_ids or len(segmented_ids) != len(segmented):
        raise ValueError("Raw and segmented metadata must contain the same unique image IDs")
    if len(submission_ids) != len(sample) or submission_ids != test_ids:
        raise ValueError("Sample submission IDs do not match test metadata")
    for folder, entries in ((RAW, original), (segmented_root, segmented)):
        missing_images = [row["path"] for row in entries if not (folder / row["path"]).is_file()]
        if missing_images:
            raise FileNotFoundError(f"{folder}: missing {len(missing_images)} images; first: {missing_images[0]}")
    belly = DATASETS / "lizard_bellies"
    if belly.exists() and not (belly / "crops.csv").is_file():
        raise FileNotFoundError(f"{belly}: missing crops.csv")


def stage_tree(source, destination):
    count = size = 0
    for current, dirs, files in os.walk(source):
        dirs[:] = [name for name in dirs if not name.startswith(".") and name != "_manifests"]
        relative = Path(current).relative_to(source)
        for name in files:
            if name.startswith("."):
                continue
            original = Path(current) / name
            if not original.is_file() or original.is_symlink():
                raise ValueError(f"Expected a regular file: {original}")
            target = destination / relative / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, target)
            count += 1
            size += original.stat().st_size
    return count, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "drive_package")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    sources = (
        (RAW, "animal-clef-26-zcu-fav"),
        (DATASETS / "segmented_mpv_final", "datasets/segmented_mpv_final"),
        (DATASETS / "lizard_bellies", "datasets/lizard_bellies"),
        (CHECKPOINTS, "checkpoints"),
    )
    if any(output.is_relative_to(source.resolve()) for source, _ in sources if source.exists()):
        parser.error("Output must be outside the input directories")
    check_inputs()
    output.mkdir(parents=True)
    total_count = total_size = 0
    for source, relative in sources:
        if not source.exists():
            continue
        count, size = stage_tree(source, output / relative)
        print(f"{relative}: {count} files, {size / 2**30:.2f} GiB")
        total_count += count
        total_size += size
    print(f"Staged {total_count} files ({total_size / 2**30:.2f} GiB) at {output}")
    print("Hard links share local disk space. Upload the files, not a shortcut to this folder.")


if __name__ == "__main__":
    main()
