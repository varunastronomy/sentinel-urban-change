"""Map candidates from aligned, projected 10 m Sentinel-2 inputs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
import torch

from benchmark import PairedUNet, infer
from quality import align_and_screen


def read_inputs(before, after, bands, cirrus_band, scale, max_pixels):
    frames, footprints, cirrus = [], [], []
    with rasterio.open(before) as first, rasterio.open(after) as second:
        grid = first.transform
        if first.crs is None or not first.crs.is_projected or first.crs.linear_units_factor[1] != 1:
            raise ValueError("Use a projected CRS with metre units, such as the local UTM zone.")
        if not np.allclose((grid.a, grid.b, grid.d, grid.e), (10, 0, 0, -10)):
            raise ValueError("Use a north-up 10 m grid.")
        if (first.crs, grid, first.shape) != (second.crs, second.transform, second.shape):
            raise ValueError("Both inputs must have identical CRS, transform, width and height.")
        if first.width * first.height > max_pixels:
            raise ValueError(f"The inputs exceed {max_pixels:,} pixels. Crop both to a common area.")
        indexes = (*bands, cirrus_band) if cirrus_band else bands
        for source in (first, second):
            if max(indexes) > source.count:
                raise ValueError(f"Requested band is missing from {source.name}.")
            data = source.read(indexes, out_dtype="float32", masked=True)
            values = data.filled(0)
            valid = (~np.ma.getmaskarray(data) & np.isfinite(values)).all(axis=0)
            valid &= (values[:4] > 0).any(axis=0)
            values[:, ~valid] = 0
            values = np.clip(values * scale, 0, 1)
            frames.append(values[:4])
            footprints.append(valid)
            if cirrus_band:
                cirrus.append(values[4])
        profile = dict(driver="GTiff", height=first.height, width=first.width,
                       crs=first.crs, transform=grid, compress="deflate", tiled=True)
    return np.stack(frames), np.stack(footprints), np.stack(cirrus) if cirrus else None, profile


def ring_area(ring):
    return abs(sum(x0*y1 - x1*y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))) / 2


def write_layer(filename, image, profile, nodata):
    with rasterio.open(filename, "w", count=1, dtype=image.dtype, nodata=nodata, **profile) as dst:
        dst.write(image, 1)


def run(before, after, weights, output, *, bands, cirrus_band, scale, min_pixels, threads,
        max_pixels, register=False, screen_cloud_shadow=False, threshold=None):
    torch.set_num_threads(threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    pair, available, cirrus, profile = read_inputs(before, after, bands, cirrus_band, scale, max_pixels)
    pair, overlap, cloud, shadow, offset, tiles = align_and_screen(
        pair, available, cirrus, register=register
    )
    valid = overlap & ~(cloud | shadow) if screen_cloud_shadow else overlap
    model = PairedUNet()
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    if threshold is None:
        baseline = float(payload["threshold"])
        threshold = float(payload.get("registered_threshold", baseline)) if register else baseline
    if not 0 < threshold < 1:
        raise ValueError("Model threshold must be between 0 and 1.")
    model.load_state_dict(payload["state_dict"])
    score = infer(model, pair) if valid.any() else np.zeros(valid.shape, dtype=np.float32)
    change = valid & (score >= threshold)
    quality = np.select((~overlap, cloud, shadow), (255, 1, 2), default=0).astype(np.uint8)
    candidates = []
    for geometry, _ in shapes(change.astype(np.uint8), mask=change, transform=profile["transform"]):
        shell, *holes = geometry["coordinates"]
        # The geometry is still in the input's metre-based grid.
        area = ring_area(shell) - sum(map(ring_area, holes))
        pixels = round(area / 100)
        if pixels < min_pixels:
            continue
        candidates.append({"type": "Feature",
            "geometry": transform_geom(profile["crs"], "EPSG:4326", geometry, precision=8),
            "properties": {"pixel_count": pixels, "grid_area_m2": int(pixels * 100)}})
    with TemporaryDirectory(prefix=".urban-change-", dir=output.parent) as temporary:
        stage = Path(temporary) / "products"
        stage.mkdir()
        write_layer(stage / "change.tif", np.where(valid, change, 255).astype(np.uint8), profile, 255)
        write_layer(stage / "score.tif", np.where(valid, score, -9999).astype(np.float32), profile, -9999)
        write_layer(stage / "quality.tif", quality, profile, 255)
        (stage / "candidates.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": candidates}) + "\n")
        report = {"before": str(before), "after": str(after), "model": str(weights),
                  "threshold": threshold, "score_calibrated": False,
                  "grid_crs": profile["crs"].to_string(), "reflectance_scale": scale,
                  "r_g_b_nir_bands": bands, "cirrus_band": cirrus_band, "total_pixels": int(valid.size),
                  "registration_enabled": register, "cloud_shadow_withholding_enabled": screen_cloud_shadow,
                  "usable_pixels": int(valid.sum()), "usable_fraction": float(valid.mean()),
                  "outside_overlap_pixels": int((~overlap).sum()),
                  "possible_cloud_pixels": int(cloud.sum()), "possible_shadow_pixels": int(shadow.sum()),
                  "shift_rows_columns_applied_to_after": offset, "registration_support_tiles": tiles,
                  "candidate_pixels": int(change.sum()), "exported_polygons": len(candidates),
                  "minimum_export_polygon_pixels": min_pixels}
        (stage / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bands", type=int, nargs=4, default=(1, 2, 3, 4), metavar=("R", "G", "B", "NIR"))
    parser.add_argument("--cirrus-band", type=int)
    parser.add_argument("--scale", type=float, default=.0001)
    parser.add_argument("--threshold", type=float, help="Override the stored model score cutoff.")
    parser.add_argument("--min-pixels", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-pixels", type=int, default=4_000_000)
    parser.add_argument("--register", action="store_true", help="Attempt a residual translation of up to two pixels.")
    parser.add_argument("--screen-cloud-shadow", action="store_true", help="Withhold flagged pixels in outputs.")
    args = parser.parse_args()
    band_numbers = [*args.bands, *([args.cirrus_band] if args.cirrus_band is not None else [])]
    if (min(*band_numbers, args.min_pixels, args.threads, args.max_pixels) < 1
            or len(set(band_numbers)) != len(band_numbers) or not np.isfinite(args.scale) or args.scale <= 0):
        parser.error("Use distinct positive band numbers and positive finite configuration values.")
    try:
        report = run(args.before, args.after, args.model, args.out, bands=args.bands,
                     cirrus_band=args.cirrus_band, scale=args.scale, min_pixels=args.min_pixels,
                     threads=args.threads, max_pixels=args.max_pixels, register=args.register,
                     screen_cloud_shadow=args.screen_cloud_shadow, threshold=args.threshold)
    except (ValueError, OSError, rasterio.errors.RasterioError) as error:
        parser.exit(2, f"Mapping failed: {error}\n")
    print(f"{report['exported_polygons']} polygons · {report['usable_fraction']:.1%} usable area · {args.out}")


if __name__ == "__main__":
    main()
