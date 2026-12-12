"""Compare spectral differencing, a spatial baseline, and a pair-input U-Net."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("Spectral difference", "Spatial tree", "Paired U-Net")
PROBABILITY_GRID = np.round(np.arange(.05, .96, .05), 2)
SPECTRAL_GRID = np.geomspace(.004, .35, 45)


class Block(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True))


class PairedUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Block(4, 8)
        self.second = Block(8, 12)
        self.core = Block(24, 16)
        self.decode1 = Block(40, 12)
        self.decode2 = Block(28, 8)
        self.mask = nn.Conv2d(8, 1, 1)

    def forward(self, pair):
        n = len(pair)
        frames = self.first(pair.flatten(0, 1))
        half = self.second(F.max_pool2d(frames, 2))

        def compare(features):
            first, last = features.reshape(n, 2, *features.shape[1:]).unbind(dim=1)
            return torch.cat((last, (last - first).abs()), dim=1)

        middle = compare(half)
        lower = self.core(F.max_pool2d(middle, 2))
        lower = F.interpolate(lower, size=middle.shape[-2:], mode="bilinear", align_corners=False)
        lower = self.decode1(torch.cat((lower, middle), dim=1))
        lower = F.interpolate(lower, size=frames.shape[-2:], mode="bilinear", align_corners=False)
        return self.mask(self.decode2(torch.cat((lower, compare(frames)), dim=1)))[:, 0]


def load_scenes(root):
    spec = json.loads((root / "manifest.json").read_text())
    scenes = defaultdict(list)
    seen = set()
    for entry in spec["cities"]:
        if entry["city"] in seen or entry["split"] not in ("train", "val", "test"):
            raise ValueError("Duplicate city or unsupported split in the manifest.")
        seen.add(entry["city"])
        with np.load(root / (entry["city"] + ".npz"), allow_pickle=False) as data:
            x = np.clip(data["imagery"].astype(np.float32) / 10000, 0, 1)
            y = data["labels"]
        if x.shape != (2, 4, *y.shape):
            raise ValueError(f"Invalid prepared image shape in {entry['city']}")
        scenes[entry["split"]].append((entry, x, y))
    if {name: len(scenes[name]) for name in ("train", "val", "test")} != {"train": 11, "val": 3, "test": 10}:
        raise ValueError("Expected 11 training, 3 validation, and 10 test cities.")
    return scenes


def masked_mean(x, valid, width):
    numerator = uniform_filter(np.where(valid, x, 0).astype(np.float32), width, mode="nearest")
    support = uniform_filter(valid.astype(np.float32), width, mode="nearest")
    return np.divide(numerator, support, out=np.zeros_like(numerator), where=support > 1e-4)


def features(pair, valid):
    before, after = pair
    delta = after - before
    offset = np.median(delta[:, valid], axis=1) if valid.any() else np.zeros(4)
    centered = delta - offset.astype(np.float32)[:, None, None]
    score = masked_mean(np.sqrt(np.mean(centered**2, axis=0)), valid, 3)
    ndvi_before = (before[3] - before[0]) / np.maximum(before[3] + before[0], .01)
    ndvi_after = (after[3] - after[0]) / np.maximum(after[3] + after[0], .01)
    vegetation_change = ndvi_after - ndvi_before
    context = [*before, *after, *centered, *np.abs(centered), score, ndvi_before,
               ndvi_after, vegetation_change]
    for width in (5, 15):
        context.extend(masked_mean(feature, valid, width) for feature in (score, vegetation_change, centered[3]))
    return score, np.stack(context)


def score_tree(samples, labels, model):
    flat = samples.reshape(samples.shape[0], -1)
    indices = np.flatnonzero(labels >= 0)
    prediction = np.zeros(labels.shape, dtype=np.float32)
    for start in range(0, len(indices), 50000):
        part = indices[start:start+50000]
        prediction.flat[part] = model.predict_proba(flat[:, part].T)[:, 1]
    return prediction


def train_tree(scenes, seed):
    rng = np.random.default_rng(seed)
    samples, labels = [], []
    for _, pair, label in scenes:
        spectral, spatial = features(pair, label >= 0)
        selected = []
        for cls, cap in ((0, 5500), (1, 4000)):
            eligible = np.flatnonzero(label == cls)
            if len(eligible) > cap and cls == 0:
                hard = eligible[spectral.flat[eligible] >= np.quantile(spectral.flat[eligible], .9)]
                distractors = rng.choice(hard, min(1800, len(hard)), replace=False)
                remaining = np.setdiff1d(eligible, distractors, assume_unique=True)
                eligible = np.r_[distractors, rng.choice(remaining, cap - len(distractors), replace=False)]
            elif len(eligible) > cap:
                eligible = rng.choice(eligible, cap, replace=False)
            selected.extend(eligible)
        samples.append(spatial.reshape(spatial.shape[0], -1)[:, selected].T)
        labels.append(label.flat[selected])
    X, y = np.concatenate(samples), np.concatenate(labels)
    model = HistGradientBoostingClassifier(max_iter=32, max_leaf_nodes=19, learning_rate=.13,
                                           l2_regularization=1., early_stopping=False, random_state=seed)
    model.fit(X, y)
    return model, len(y)


def patch_stream(scenes, rng, patches, side=64):
    positives = [np.argwhere(label == 1) for _, _, label in scenes]
    city_with_change = [i for i, loc in enumerate(positives) if len(loc)]
    for n in range(patches):
        i = rng.choice(city_with_change) if n % 2 == 0 else rng.integers(len(scenes))
        _, pair, label = scenes[i]
        h, w = label.shape
        if n % 2 == 0:
            y, x = positives[i][rng.integers(len(positives[i]))]
            shift = rng.integers(side//4, 3*side//4, size=2)
            y0, x0 = int(np.clip(y - shift[0], 0, h-side)), int(np.clip(x - shift[1], 0, w-side))
        else:
            y0, x0 = rng.integers(h-side+1), rng.integers(w-side+1)
        data = pair[:, :, y0:y0+side, x0:x0+side]
        target = label[y0:y0+side, x0:x0+side]
        if rng.random() < .5:
            data, target = data[..., ::-1], target[:, ::-1]
        yield np.ascontiguousarray(data), np.ascontiguousarray(target)


@torch.inference_mode()
def infer(model, pair, side=240, halo=16):
    """Score full resolution tiles and crop overlapping context."""
    model.eval()
    shape = pair.shape[-2:]
    score = np.empty(shape, dtype=np.float32)
    for y in range(0, shape[0], side):
        for x in range(0, shape[1], side):
            bottom, right = min(y+side, shape[0]), min(x+side, shape[1])
            y0, x0 = max(0,y-halo), max(0,x-halo)
            window = pair[:, :, y0:bottom+halo, x0:right+halo]
            data = torch.from_numpy(np.ascontiguousarray(window))[None] * 4
            h, w = window.shape[-2:]
            data = F.pad(data.reshape(1,8,h,w),(0,(-w)%4,0,(-h)%4),mode="replicate").reshape(
                1,2,4,h+(-h)%4,w+(-w)%4)
            values = model(data).sigmoid().numpy()[0]
            score[y:bottom,x:right] = values[y-y0:bottom-y0,x-x0:right-x0]
    return score


def event_counts(scores, label, grid):
    valid = label >= 0
    is_change = label[valid] == 1
    bins = np.searchsorted(grid, scores[valid], side="right")
    histogram = np.stack([np.bincount(bins[is_change == i], minlength=len(grid)+1) for i in (0,1)])
    fp, tp = histogram[:,1:][:,::-1].cumsum(axis=1)[:,::-1]
    return np.stack((tp, fp, histogram[1].sum()-tp, histogram[0].sum()-fp), axis=1)


def measures(count):
    tp, fp, fn, tn = map(int, count)
    return {"change_f1": 2*tp/max(2*tp+fp+fn,1), "change_iou": tp/max(tp+fp+fn,1),
            "precision": tp/max(tp+fp,1), "recall": tp/max(tp+fn,1),
            "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn}


def tune(validation, grid):
    by_city = np.stack([event_counts(score, y, grid) for score, y in validation])
    tp, fp, fn, _ = np.moveaxis(by_city, -1, 0)
    by_threshold = (2*tp/np.maximum(2*tp+fp+fn,1)).mean(axis=0)
    selected = np.argmax(by_threshold)
    return float(grid[selected]), float(by_threshold[selected])


def train_unet(training, validation, epochs, patches, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairedUNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        stream = list(patch_stream(training, rng, patches))
        for start in range(0, len(stream), 8):
            examples, masks = zip(*stream[start:start+8])
            x = torch.from_numpy(np.stack(examples)) * 4
            y = torch.from_numpy(np.stack(masks))
            valid = y >= 0
            if not valid.any():
                continue
            target = (y[valid] == 1).float()
            output = model(x)[valid]
            prob = output.sigmoid()
            loss = F.binary_cross_entropy_with_logits(output, target)
            loss = loss + 1 - (2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        threshold, val = tune([(infer(model, x), y) for _, x, y in validation], PROBABILITY_GRID)
        print(f"Paired U-Net epoch {epoch}/{epochs} · validation macro F1 {val:.3f}", flush=True)
        if best is None or val > best[0]:
            best = (val, epoch, threshold, {key: value.detach().clone() for key,value in model.state_dict().items()})
    val, epoch, threshold, weights = best
    model.load_state_dict(weights)
    return model, epoch, threshold, val


def display_rgb(image, limits):
    color = np.moveaxis(image[:3], 0, -1)
    return np.clip((color-limits[0])/np.maximum(limits[1]-limits[0],.02), 0, 1)**.75


def save_example(output, meta, x, y, decisions):
    lower, upper = np.quantile(np.moveaxis(x[:, :3], 1, -1).reshape(-1,3), [.02,.98], axis=0)
    observed = display_rgb(x[1], (lower, upper))
    before = display_rgb(x[0], (lower, upper))
    def overlay(prediction):
        rendered = observed.copy()
        reference = y == 1
        palette = ((prediction & reference, [0.,1.,.85]), (prediction & ~reference & (y>=0),[1.,.24,.32]),
                   (~prediction & reference,[1.,.79,.19]))
        for include, color in palette:
            rendered[include] = .3*rendered[include]+.7*np.asarray(color)
        rendered[y < 0] = .5
        return rendered
    panels = [("Before",before),("After",observed),("Reference change",overlay(y==1))]
    panels += [(name, overlay(mask)) for name,mask in decisions.items()]
    fig, axes = plt.subplots(2,3,figsize=(12,7.5),layout="constrained")
    for ax,(name,rgb) in zip(axes.flat,panels):
        ax.imshow(rgb)
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle(f"{meta['city'].replace('_',' ').title()} · held-out Sentinel-2 pair\n"
                 "Cyan matched change · Red false alert · Yellow missed change")
    fig.savefig(output / f"{meta['city']}-comparison.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/oscd"))
    p.add_argument("--out",type=Path,default=Path("runs/first-benchmark"))
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--patches",type=int,default=96)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args()
    if min(args.epochs,args.patches,args.threads)<1:
        p.error("Epochs, patches and threads must be positive.")
    start=time.perf_counter()
    torch.set_num_threads(args.threads)
    split=load_scenes(args.data)
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=args.threads):
        tree, n=train_tree(split["train"],args.seed)
        print(f"Fitted spatial baseline on {n:,} training pixels",flush=True)
        thresholds, val_scores = {}, {}
        validation = defaultdict(list)
        for _,x,y in split["val"]:
            spectral, spatial=features(x,y>=0)
            validation[MODES[0]].append((spectral,y))
            validation[MODES[1]].append((score_tree(spatial,y,tree),y))
        for name, grid in zip(MODES[:2],(SPECTRAL_GRID,PROBABILITY_GRID)):
            thresholds[name], val_scores[name]=tune(validation[name],grid)
        model,epoch,thresholds[MODES[2]],val_scores[MODES[2]]=train_unet(
            split["train"],split["val"],args.epochs,args.patches,args.seed
        )
        joblib.dump({"model":tree,"threshold":thresholds[MODES[1]]},args.out/"spatial-tree.joblib",compress=3)
        torch.save({"state_dict":model.state_dict(),"threshold":thresholds[MODES[2]]},
                   args.out/"paired-unet.pt")
        examples={row[0]["city"] for row in split["test"] if row[0]["change"]>=250}
        examples=set(sorted(examples)[:2])
        records=[]
        for meta,x,y in split["test"]:
            spectral,spatial=features(x,y>=0)
            predictions=(spectral,score_tree(spatial,y,tree),infer(model,x))
            decisions={}
            for name,score in zip(MODES,predictions):
                limit=thresholds[name]
                records.append({"city":meta["city"],"method":name,
                                **measures(event_counts(score,y,np.array([limit]))[0])})
                decisions[name]=score>=limit
            if meta["city"] in examples:
                save_example(args.out,meta,x,y,decisions)
                image=np.where(y<0,np.uint8(255),decisions[MODES[2]].astype(np.uint8))
                Image.fromarray(image).save(args.out/f"{meta['city']}-unet-mask.png")
            print(f"Test city scored · {meta['city']}",flush=True)
    with (args.out/"city-metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary={}
    for name in MODES:
        rows=[r for r in records if r["method"]==name]
        counts=[sum(r[k] for r in rows) for k in ("true_positive","false_positive","false_negative","true_negative")]
        summary[name]={"mean_city_f1":float(np.mean([r["change_f1"] for r in rows])),
                       **measures(counts)}
        print(f"{name:20} · mean city F1 {summary[name]['mean_city_f1']:.3f} · pooled F1 {summary[name]['change_f1']:.3f}")
    info={"results":summary,"splits":{part:[meta["city"] for meta,_,_ in cities] for part,cities in split.items()},
          "thresholds":thresholds,"validation_mean_city_f1":val_scores,"selected_unet_epoch":epoch,
          "seed":args.seed,"epochs":args.epochs,"patches_per_epoch":args.patches,
          "test_pixels":sum(meta["valid"] for meta,_,_ in split["test"]),
          "test_change_pixels":sum(meta["change"] for meta,_,_ in split["test"]),
          "examples":sorted(examples),"runtime_seconds":time.perf_counter()-start}
    (args.out/"run.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    main()
