# Urban Change Detection with Sentinel-2

Can a model distinguish changes to the built environment between two satellite images of a city it has never seen? This project uses the Onera Satellite Change Detection challenge with real Sentinel-2 image pairs and pixel-level change labels.

## First benchmark

The test split spans **10 Sentinel-2 scene pairs and 3,077,936 valid pixels**. Change labels account for **5.2%** of evaluated pixels.

| Method | Mean city F1 | Pooled change F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Spectral difference | 0.338 | 0.336 | 24.0% | 56.4% |
| Spatial tree | 0.383 | 0.388 | 27.9% | 63.7% |
| Paired U-Net | 0.383 | 0.469 | 44.2% | 50.0% |

The paired U-Net improved pooled F1 over spectral differencing and produced fewer false alerts. It matched the spatial tree on mean city F1 to three decimal places. Performance varied sharply across individual scenes, so the pooled gain gives only part of the picture.

![Before-and-after Sentinel-2 images, reference changes, and three model comparisons in Brasília](example/brasilia-comparison.png)

[Chongqing before-and-after comparison](example/chongqing-comparison.png) · [Per-city results](example/city-metrics.csv) · [Run configuration](example/run.json)

The figures use the benchmark acquisitions on 16 September 2015 and 17 October 2017 for Brasília and 14 April 2017 and 2 April 2018 for Chongqing.

## Evaluation design

- **Hold out whole cities.** Use 11 cities for training, three for selecting thresholds and the U-Net epoch, and all 10 official test cities for final evaluation. The validation cities are Cupertino, Rennes, and Saclay East. Saclay East and West are neighboring sectors used for validation and testing, respectively. Both are excluded from training.
- **Use the public paired imagery.** Work with the four native 10 m visible and near-infrared bands on the dataset-provided aligned grid. The three methods compare robust spectral differencing, gradient boosting on local spectral features, and a shared-encoder U-Net.
- **Evaluate changed pixels.** Mean city F1 gives each city equal weight. Pooled F1, precision, and recall show how the models perform across all valid test pixels. All model choices use validation cities only.
- **Inspect errors on imagery.** The before-and-after examples show genuine Sentinel-2 RGB views. Overlays distinguish matches, false alerts, and missed changes. The output masks use the benchmark pixel grid. The rectified source TIFFs used here carry no coordinate reference system.

## Reproduce

Use Python 3.10 or later. The Linux example installs CPU PyTorch and fetches the official mirrored archives using pinned release hashes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_oscd.py
python benchmark.py
```

Results and model weights are written under `runs/first-benchmark/`. Example masks use 0 for unchanged, 1 for predicted change, and 255 for invalid input.

## Data and scope

OSCD contains 24 image pairs from 2015–2018 and change labels focused on the built environment. Construction, demolition, vegetation change, and inconsistent acquisition conditions can look similar in the available bands. Scores describe this historical benchmark and require separate validation for a current monitoring application. Example imagery contains modified Copernicus Sentinel data. Refer to the [OSCD project page](https://rcdaudt.github.io/oscd/) and [Caye Daudt et al. (2018)](https://doi.org/10.1109/IGARSS.2018.8518015).
