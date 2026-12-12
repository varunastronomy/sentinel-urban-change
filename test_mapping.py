"""Regression coverage for geographic validity, nodata, and residual shift direction."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter, shift
import torch

from benchmark import PairedUNet
from map_change import read_inputs, run
from quality import align_and_screen


class MappingTest(unittest.TestCase):
    def test_registration_moves_second_image_back(self):
        texture = gaussian_filter(np.random.default_rng(42).random((192, 192)), 1).astype(np.float32)
        texture += .1
        translated = shift(texture, (0, 1), order=1, mode="nearest")
        pair = np.stack((np.stack([texture] * 4), np.stack([translated] * 4)))
        aligned, overlap, _, _, offset, support = align_and_screen(pair, np.ones((2, 192, 192), bool))
        self.assertGreaterEqual(support, 3)
        self.assertAlmostEqual(offset[1], -1, delta=.25)
        raw_error = np.abs(pair[0, 0] - pair[1, 0])[overlap].mean()
        aligned_error = np.abs(aligned[0, 0] - aligned[1, 0])[overlap].mean()
        self.assertLess(aligned_error, .25 * raw_error)

    def test_raster_nodata_flag_and_polygon(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = (root / name for name in ("first.tif", "second.tif"))
            profile = dict(driver="GTiff", width=64, height=64, count=4, dtype="uint16",
                           crs="EPSG:32630", transform=from_origin(490000, 5300000, 10, 10), nodata=0)
            imagery = np.full((4, 64, 64), 1000, dtype=np.uint16)
            imagery[:, 0, :] = 0
            for path in (first, second):
                with rasterio.open(path, "w", **profile) as dst:
                    dst.write(imagery)
            model = PairedUNet()
            for parameter in model.parameters():
                torch.nn.init.zeros_(parameter)
            weights = root / "model.pt"
            torch.save({"state_dict": model.state_dict(), "threshold": .4}, weights)
            out = root / "out"
            report = run(first, second, weights, out, bands=(1, 2, 3, 4), cirrus_band=None,
                         scale=.0001, min_pixels=4, threads=1, max_pixels=5000)
            self.assertEqual(report["candidate_pixels"], 63 * 64)
            with rasterio.open(out / "change.tif") as src:
                self.assertEqual((src.crs, src.transform), (rasterio.crs.CRS.from_epsg(32630), profile["transform"]))
                self.assertEqual(src.nodata, 255)
                self.assertTrue((src.read(1)[0] == 255).all())
            features = json.loads((out / "candidates.geojson").read_text())["features"]
            self.assertEqual(len(features), 1)
            self.assertEqual(features[0]["properties"]["grid_area_m2"], 63 * 64 * 100)
            lon, lat = features[0]["geometry"]["coordinates"][0][0]
            self.assertTrue(-4 < lon < -2 and 47 < lat < 49)
            with self.assertRaises(FileExistsError):
                run(first, second, weights, out, bands=(1, 2, 3, 4), cirrus_band=None,
                    scale=.0001, min_pixels=4, threads=1, max_pixels=5000)
            with rasterio.open(second, "r+") as src:
                src.transform = from_origin(490010, 5300000, 10, 10)
            with self.assertRaisesRegex(ValueError, "identical CRS"):
                read_inputs(first, second, (1, 2, 3, 4), None, .0001, 5000)


if __name__ == "__main__":
    unittest.main()
