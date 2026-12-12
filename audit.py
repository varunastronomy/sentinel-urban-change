"""Audit official OSCD alerts and fit a separate geographic holdout model."""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from benchmark import (PairedUNet, PROBABILITY_GRID, display_rgb, event_counts,
                       infer, load_scenes, measures, train_unet, tune)
from prepare_oscd import read_image
from quality import align_and_screen

METROS = {
    "aguasclaras": "Brasília", "brasilia": "Brasília",
    "bercy": "Paris", "paris": "Paris", "saclay_e": "Paris", "saclay_w": "Paris",
}
TEST = {"Brasília", "Paris", "chongqing", "dubai", "lasvegas", "norcia"}
VAL = {"cupertino", "rennes", "montpellier", "valencia"}


def metro_split(scenes):
    result = {name: [] for name in ("train", "val", "test")}
    for group in scenes.values():
        for record in group:
            city = record[0]["city"]
            metro = METROS.get(city, city)
            part = "test" if metro in TEST else "val" if metro in VAL else "train"
            result[part].append(record)
    return {part: sorted(rows, key=lambda row: row[0]["city"]) for part, rows in result.items()}


def cirrus_members(archive):
    result = {}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.name == "B10.tif" and path.parent.name in {"imgs_1_rect", "imgs_2_rect"}:
            result[path.parts[-3], path.parent.name] = name
    return result


def score_scene(model, scene, archive, members):
    meta, pair, label = scene
    cirrus = np.stack([read_image(archive, members[meta["city"], frame])
                       for frame in ("imgs_1_rect", "imgs_2_rect")]).astype(np.float32) / 10000
    available = (pair > 0).any(axis=1)
    aligned, overlap, cloud, shadow, offset, support = align_and_screen(pair, available, cirrus)
    raw = infer(model, pair)
    registered = infer(model, aligned) if any(offset) else raw
    nir, red = pair[:, 3], pair[:, 0]
    ndvi = (nir - red) / np.maximum(nir + red, 1e-5)
    vegetation = (ndvi.max(axis=0) > .35) & (np.abs(ndvi[0] - ndvi[1]) > .15)
    withhold = cloud | shadow
    return {"meta": meta, "pair": pair, "label": label, "raw": raw,
            "registered": np.where(overlap, registered, -1),
            "screened": np.where(overlap & ~withhold, registered, -1),
            "overlap": overlap, "cloud": cloud, "shadow": shadow,
            "vegetation": vegetation, "offset": offset, "support": support}


def review_threshold(validation, lower):
    grid = PROBABILITY_GRID[PROBABILITY_GRID >= lower]
    tp, fp, fn, _ = sum(event_counts(row["screened"], row["label"], grid)
                        for row in validation).T
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    meets_goal = (fp <= .8 * fp[0]) & (recall >= .5 * recall[0]) & (fp[0] > 0) & (tp > 0)
    eligible = np.flatnonzero(meets_goal)
    # Keep the baseline if no cutoff meets the false-positive reduction and recall constraints.
    index = int(eligible[0]) if eligible.size else 0
    return float(grid[index]), float(precision[index]), float(recall[index]), bool(eligible.size)


def assess(row, method, score, threshold, footprint):
    label = row["label"]
    valid = label >= 0
    false_alert = (score >= threshold) & (label == 0)
    return {"city": row["meta"]["city"], "method": method, "threshold": threshold,
            **measures(event_counts(score, label, np.array([threshold]))[0]),
            "labeled_pixels": int(valid.sum()),
            "observed_pixels": int((valid & footprint).sum()),
            "withheld_change_pixels": int(((label == 1) & ~footprint).sum()),
            "false_alert_pixels_near_cloud": int((false_alert & row["cloud"]).sum()),
            "false_alert_pixels_near_shadow": int((false_alert & row["shadow"]).sum()),
            "false_alert_pixels_vegetation_proxy": int((false_alert & row["vegetation"]).sum())}


def summarize(rows):
    result = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        current = [row for row in rows if row["method"] == method]
        combined = {key: sum(row[key] for row in current) for key in (
            "true_positive", "false_positive", "false_negative", "true_negative",
            "labeled_pixels", "observed_pixels", "withheld_change_pixels",
            "false_alert_pixels_near_cloud", "false_alert_pixels_near_shadow",
            "false_alert_pixels_vegetation_proxy")}
        result[method] = {**combined, **measures([
            combined[key] for key in ("true_positive", "false_positive", "false_negative", "true_negative")
        ]), "coverage": combined["observed_pixels"] / combined["labeled_pixels"],
          "mean_city_f1": float(np.mean([row["change_f1"] for row in current]))}
    return result


def save_gif(out, row, threshold):
    first, second = row["pair"]
    labels = row["label"]
    change = (row["screened"] >= threshold) & (labels >= 0)
    qa = (row["cloud"] | row["shadow"]) & (labels >= 0)
    valid = labels >= 0
    limits = np.percentile(row["pair"][:, :3, valid], [2, 98], axis=(0, 2))
    limits = [limit.reshape(1, 1, 3) for limit in limits]
    rgb = [display_rgb(image, limits) * 255 for image in (first, second)]
    overlays = rgb[1].copy()
    overlays[qa] = .4 * overlays[qa] + .6 * np.array([80, 155, 233])
    overlays[change] = .25 * overlays[change] + .75 * np.array([245, 135, 72])
    reference = rgb[1].copy()
    reference[labels == 1] = .25 * reference[labels == 1] + .75 * np.array([82, 222, 158])
    city = row["meta"]["city"]
    captions = [f"BEFORE  /  {row['meta']['dates'][0]}", f"AFTER  /  {row['meta']['dates'][1]}",
                "MODEL  /  ORANGE = CANDIDATE, BLUE = QUALITY MASK",
                "REFERENCE  /  GREEN = LABELED CHANGE"]
    frames = []
    for image, caption in zip((*rgb, overlays, reference), captions):
        visual = Image.fromarray(image.astype(np.uint8))
        visual.thumbnail((768, 490), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (800, 600), (17, 23, 32))
        canvas.paste(visual, ((800 - visual.width) // 2, 69 + (490 - visual.height) // 2))
        draw = ImageDraw.Draw(canvas)
        draw.text((23, 13), f"{city.upper()}  /  SENTINEL-2", fill="#ccecdf", font=ImageFont.load_default(size=24))
        draw.text((23, 43), caption, fill="white", font=ImageFont.load_default(size=16))
        draw.text((23, 571), "OSCD benchmark  /  Modified Copernicus Sentinel data",
                  fill="#c3cbda", font=ImageFont.load_default(size=15))
        frames.append(canvas)
    frames[0].save(out / f"{city}-before-after.gif", save_all=True, append_images=frames[1:],
                   duration=[1250, 1250, 1900, 1700], loop=0, optimize=True)


def evaluate(model, validation, testing, baseline, archive, out, name):
    members = cirrus_members(archive)
    val = [score_scene(model, scene, archive, members) for scene in validation]
    aligned, _ = tune([(row["registered"], row["label"]) for row in val], PROBABILITY_GRID)
    review, precision, recall, achieved = review_threshold(val, aligned)
    rows, shifts = [], {}
    for scene in testing:
        row = score_scene(model, scene, archive, members)
        observed = row["overlap"] & ~(row["cloud"] | row["shadow"])
        configurations = (
            ("Raw", row["raw"], baseline, row["label"] >= 0),
            ("Registered", row["registered"], aligned, row["overlap"]),
            ("Registered + QA", row["screened"], aligned, observed),
            ("Review threshold", row["screened"], review, observed),
        )
        for method, score, threshold, area in configurations:
            rows.append(assess(row, method, score, threshold, area))
        city = scene[0]["city"]
        shifts[city] = {"shift_rows_columns": row["offset"], "tiles": row["support"]}
        if name == "official" and city == "chongqing":
            save_gif(out, row, aligned)
    with (out / f"{name}-audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"results": summarize(rows), "thresholds": {"raw": baseline, "registered_and_qa": aligned,
            "review": review}, "review_validation": {"precision": precision, "recall": recall,
            "target_met": achieved}, "registration": shifts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/oscd"))
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/first-benchmark/paired-unet.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality-audit"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    official = load_scenes(args.data)
    metro = metro_split(official)
    with ZipFile(args.archives / "Onera Satellite Change Detection dataset - Images.zip") as archive:
        baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
        model = PairedUNet()
        model.load_state_dict(baseline["state_dict"])
        report = {"official": evaluate(model, official["val"], official["test"],
                    baseline["threshold"], archive, args.out, "official")}
        model, epoch, threshold, val_f1 = train_unet(metro["train"], metro["val"], 5, 96, 42)
        report["metro"] = evaluate(model, metro["val"], metro["test"], threshold, archive, args.out, "metro")
        report["metro"].update({"epoch": epoch, "validation_f1": val_f1, "seed": 42,
            "groups": {split: [[row[0]["city"], METROS.get(row[0]["city"], row[0]["city"])]
                              for row in scenes] for split, scenes in metro.items()}})
        torch.save({"state_dict": model.state_dict(),
                    "threshold": threshold,
                    "registered_threshold": report["metro"]["thresholds"]["registered_and_qa"]},
                   args.out / "metro-unet.pt")
    for name, entry in report.items():
        for method, result in entry["results"].items():
            print(f"{name:8} {method:20} F1 {result['change_f1']:.3f} "
                  f"precision {result['precision']:.3f} recall {result['recall']:.3f}", flush=True)
    (args.out / "quality-audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
