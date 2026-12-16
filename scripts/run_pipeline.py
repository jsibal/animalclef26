"""Assemble cached results and compute a species only when its result is missing."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from utils import RAW, RESULTS, ROOT, read_csv

SOURCES = {
    "TexasHornedLizards": ("other_segments/sift/submission_lizard_four_merges.csv", 217),
    "SalamanderID2025": ("salamander_mpv_final/submission_salamander_final.csv", 564),
    "LynxID2025": ("lynx_compare/submission_lynx_rerank_fixed_gallery.csv", 153),
    "SeaTurtleID2022": ("turtle_predicted_views/submission_turtle_predicted_views.csv", 131),
}


def write_submission(path, ids, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, newline="", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["image_id", "cluster"])
            writer.writerows((image_id, labels[image_id]) for image_id in ids)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def inputs():
    ids = [row["image_id"] for row in read_csv(RAW / "sample_submission.csv")]
    species = {row["image_id"]: row["dataset"] for row in read_csv(RAW / "metadata.csv")
               if row["split"] == "test"}
    if len(ids) != 2409 or len(species) != len(ids) or set(ids) != set(species):
        raise ValueError("Unexpected sample submission or test metadata")
    return ids, species


def validate(dataset, keys, labels, expected_count=None):
    if set(labels) != set(keys) or len(labels) != len(keys):
        raise ValueError(f"{dataset}: missing or extra image IDs")
    if not all(isinstance(value, str) and value.startswith(f"cluster_{dataset}_")
               for value in labels.values()):
        raise ValueError(f"{dataset}: invalid cluster names")
    if expected_count is not None and len(set(labels.values())) != expected_count:
        raise ValueError(f"{dataset}: expected {expected_count} clusters")
    return labels


def read_species(path, dataset, keys, all_ids, expected_count=None):
    rows = read_csv(path)
    image_ids = [row["image_id"] for row in rows]
    valid_sets = (set(keys), set(all_ids))
    if len(image_ids) != len(set(image_ids)) or set(image_ids) not in valid_sets:
        raise ValueError(f"{path}: unexpected or repeated image IDs")
    labels = {row["image_id"]: row["cluster"] for row in rows}
    return validate(dataset, keys, {key: labels[key] for key in keys}, expected_count)


def recompute_species(dataset, keys, from_images=False):
    if dataset == "TexasHornedLizards":
        import lizard
        return lizard.predict_fresh(keys)

    if dataset == "SalamanderID2025":
        import salamander
        required = ("embedding_miewid.npz", "embedding_mega.npz", "pairs_disk.npz",
                    "pairs_aliked.npz", "pairs_superpoint.npz", "roi.npz")
        if not all((salamander.OUTPUT / name).is_file() for name in required):
            print("Salamander: computing missing embeddings and local features", flush=True)
            salamander.gpu_main([])
        try:
            return salamander.predict(keys)
        except (FileNotFoundError, ValueError, KeyError) as error:
            print(f"Salamander cache is incomplete ({error}); recomputing", flush=True)
            salamander.gpu_main([])
            return salamander.predict(keys)

    if dataset == "LynxID2025":
        import lynx
        required = ("calibration_manifest.csv", "embeddings_train.npz", "embeddings_test.npz",
                    "disk_tuning.npz", "disk_test.npz", "aliked_tuning.npz", "aliked_test.npz")
        if not from_images and all((lynx.CACHE / name).is_file() for name in required):
            return lynx.predict(keys)
        return lynx.predict_fresh(keys)

    if dataset == "SeaTurtleID2022":
        import turtle
        folder = RESULTS / "turtle_predicted_views"
        if not from_images and all((folder / name).is_file() for name in
                                   ("features.npz", "test_views.csv")):
            return turtle.predict(keys)
        return turtle.predict_fresh(keys)

    raise ValueError(f"Unknown dataset: {dataset}")


def combine(recompute=False):
    """Use original species CSVs, then generated CSVs, then feature caches/images."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    ids, species = inputs()
    combined = {}
    all_original = True
    for dataset, (relative, count) in SOURCES.items():
        keys = [image_id for image_id in ids if species[image_id] == dataset]
        original = RESULTS / relative
        generated = RESULTS / "generated" / f"{dataset}.csv"
        if original.is_file():
            labels = read_species(original, dataset, keys, ids, count)
            if recompute and dataset != "TexasHornedLizards":
                reproduced = validate(dataset, keys, recompute_species(dataset, keys), count)
                if labels != reproduced:
                    raise ValueError(f"{dataset}: feature cache differs from {original}")
            source = "saved result"
        elif generated.is_file():
            labels = read_species(generated, dataset, keys, ids)
            source = "generated result"
            all_original = False
        else:
            labels = validate(dataset, keys, recompute_species(dataset, keys))
            write_submission(generated, keys, labels)
            source = "recomputed"
            all_original = False
        print(f"{dataset}: {len(keys)} images, {len(set(labels.values()))} clusters ({source})", flush=True)
        combined.update(labels)
    if set(combined) != set(ids) or len(set(combined.values())) != sum(
            len(set(label for image_id, label in combined.items() if species[image_id] == dataset))
            for dataset in SOURCES):
        raise ValueError("Missing predictions or overlapping cluster names")
    output = ROOT / ("submission_best.csv" if all_original else "submission_generated.csv")
    write_submission(output, ids, combined)
    print(f"Saved {output}", flush=True)
    return output


def fresh():
    """Create a separate submission using the current image pipeline for all species."""
    ids, species = inputs()
    combined = {}
    for dataset in SOURCES:
        keys = [image_id for image_id in ids if species[image_id] == dataset]
        labels = validate(dataset, keys, recompute_species(dataset, keys, from_images=True))
        print(f"{dataset}: {len(keys)} images, {len(set(labels.values()))} clusters", flush=True)
        combined.update(labels)
    output = ROOT / "submission_fresh.csv"
    write_submission(output, ids, combined)
    print(f"Saved {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Compute a new submission from images")
    args = parser.parse_args()
    fresh() if args.fresh else combine()
