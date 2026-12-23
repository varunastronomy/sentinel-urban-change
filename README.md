<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="Sentinel-2 Urban Change · Compare dated acquisitions and export candidate changes for GIS review.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

# Urban Change Detection with Sentinel-2

A geospatial machine learning project that finds candidate changes between two satellite acquisitions and exports them for review in GIS. Trained and evaluated on real Sentinel-2 imagery and pixel-level labels from the Onera Satellite Change Detection (OSCD) benchmark.

[![Sentinel-2 over Chongqing before and after, with candidate changes in orange](example/sentinel-urban-change.webp)](#satellite-images-and-gifs)

[Satellite images and GIFs](#satellite-images-and-gifs) · [Benchmark results](#benchmark-results) · [Run the mapper](#map-a-georeferenced-pair)

## Satellite images and GIFs

<table>
  <tr>
    <td width="50%" align="center"><img src="example/chongqing-change-review.gif" width="100%" alt="Loop through real Sentinel-2 acquisitions over Chongqing, candidate changes and errors against the reference labels"><br><strong>Chongqing benchmark review</strong><br><sub>14 April 2017 to 2 April 2018</sub></td>
    <td width="50%" align="center"><img src="example/brittany-geotiff-to-gis.gif" width="100%" alt="Loop through two Sentinel-2 GeoTIFFs, the change raster, and the nine polygons exported for GIS review"><br><strong>Brittany GeoTIFF to GIS demo</strong><br><sub>17 to 20 May 2018</sub></td>
  </tr>
</table>

The loops use real Sentinel-2 acquisitions and model outputs. The Chongqing review compares predictions with OSCD labels. The Brittany example shows the exported GIS polygons on imagery without reference labels.

[Open the Chongqing GIF](example/chongqing-change-review.gif) · [Open the Brittany GIF](example/brittany-geotiff-to-gis.gif) · [Full Brasília comparison](example/brasilia-comparison.png) · [Full Chongqing comparison](example/chongqing-comparison.png)

## Benchmark results

| Evaluation and model | Mean scene F1 | Pooled F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Official test, spectral difference | 0.338 | 0.336 | 24.0% | 56.4% |
| Official test, spatial tree | 0.383 | 0.388 | 27.9% | 63.7% |
| Official test, paired U-Net | 0.383 | **0.469** | 44.2% | 50.0% |
| Geographic holdout, paired U-Net | 0.279 | **0.369** | 29.3% | 49.8% |
| Geographic holdout, stricter review setting | 0.261 | 0.353 | **37.6%** | 33.3% |

- **Official test** uses 10 scene pairs, 3,077,936 labeled pixels and 159,077 change pixels. The 14 original training scenes are split into 11 training and three validation scenes. Neighboring Saclay sectors appear in validation and test.
- **Geographic holdout** retrains on ten geographic groups, validates on four, and tests on six, with 3,201,541 evaluated pixels across 10 test scene pairs. Brasília and Águas Claras form one group. Paris, Bercy and both Saclay sectors form another. Groups stay in one partition. The split reuses the 24 OSCD scene pairs and provides a separate check of geographic generalization on the same data source.
- **False-alert audit** measures residual registration, cloud and shadow flagging, a vegetation-change proxy and a stricter validation-selected score cutoff. On the official test, registration plus quality screening reduced false-positive pixels from 100,291 to 96,606, but recall fell from 50.0% to 45.0% and precision fell from 44.2% to 42.6%. Registration alone reduced pooled F1 from 0.469 to 0.461. Both options are opt-in for mapping.
- **Review tradeoff** uses a cutoff selected on validation to reduce false-positive pixels by at least 20% relative to the screened validation baseline while retaining at least half its recall. On the geographic test, the resulting registered, screened setting produced 79,324 false-positive pixels versus 172,659 for the raw benchmark. Recall fell from 49.8% to 33.3%. These are pixel counts and do not estimate how many separate candidate polygons an analyst would review.

[Official audit](example/official-audit.csv) · [Geographic holdout audit](example/metro-audit.csv) · [Thresholds, splits and registration estimates](example/quality-audit.json) · [Original baselines by city](example/city-metrics.csv)

## Map a georeferenced pair

Use Python 3.10 or later. On Linux with CPU PyTorch, install the dependencies in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run the command on two included 10 m Sentinel-2 windows from Brittany, France. They have a real UTM grid and exercise the file workflow. These Level-2A scenes have no change labels, so the demo measures geospatial I/O only. [Demo acquisition IDs and output report](example/brittany-smoke.json)

```bash
python map_change.py \
  --before example/brittany-before.tif \
  --after example/brittany-after.tif \
  --model example/metro-unet.pt \
  --out runs/brittany-demo
```

For your input pair, supply co-gridded GeoTIFFs on the same north-up 10 m metre-based projection with bands in red, green, blue and near-infrared order. Adjust the order with `--bands` and reflectance scaling with `--scale`. The optional `--register` attempts a residual translation of up to two pixels. Use `--cirrus-band` for an optional co-gridded B10 in Level-1C data and `--screen-cloud-shadow` to withhold flagged pixels. The program processes cropped areas up to four million pixels by default and requires a new output directory.

| Output | Content |
| --- | --- |
| `change.tif` | 0 unchanged, 1 candidate and 255 nodata or withheld |
| `score.tif` | Uncalibrated model scores on scored pixels |
| `quality.tif` | 0 clear by heuristic, 1 possible cloud, 2 possible shadow and 255 outside valid overlap |
| `candidates.geojson` | Four-connected candidate polygons in longitude/latitude. Small components can be excluded with `--min-pixels`. The raster keeps every candidate pixel. |
| `quality.json` | Grid, thresholds, shift applied, coverage and candidate summary |

Open the GeoTIFFs and GeoJSON together in a GIS to inspect the candidates against the acquisitions.

![Brittany Sentinel-2 imagery with the nine candidate polygons exported by the mapper](example/brittany-candidate-map.webp)

## Reproduce the evaluations

```bash
python prepare_oscd.py
python benchmark.py
python audit.py
python -m unittest -v test_mapping
```

The download uses three checksum-pinned archives. The audit holds the benchmark reference grid fixed and counts withheld change pixels as misses. The vegetation flag indicates a large vegetation-index change. Seasonal effects, cloud, shadow and registration flags are diagnostics without independent cause labels. The OSCD rectified TIFFs used here have no usable map CRS, so benchmark figures use image coordinates.

## Data and scope

The model is a screening prototype for analyst review of candidate changes. The measured recall, precision and scene-to-scene variation leave substantial uncertainty for automated alerts or decisions. The Brittany pair verifies the geospatial workflow. Its different processing level and lack of reference labels leave detection accuracy unmeasured there.

The OSCD dataset is credited to Rodrigo Caye Daudt and collaborators and is catalogued under CC BY-NC-SA 4.0. The OSCD-derived media and example weights are provided for noncommercial portfolio and research evaluation under the same terms. The benchmark scenes and Brittany crops contain modified Copernicus Sentinel data (2015–2018). [OSCD dataset](https://rcdaudt.github.io/oscd/) · [Benchmark paper](https://doi.org/10.1109/IGARSS.2018.8518015) · [Dataset license listing](https://docs.torchgeo.org/en/stable/api/datasets.html) · [Creative Commons terms](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Sentinel-2 COG source](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
