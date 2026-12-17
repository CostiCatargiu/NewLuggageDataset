#!/usr/bin/env python3
"""
Hyperparameter selection on the VALIDATION split (paper Section 5.2.1, Table 6, Appendix A.4).

Every candidate of a search is trained once (the sweep scripts in train/). This script takes the
results file(s) of one or more searches, evaluates the best checkpoint of every finished run on
the validation split with COCO-style AP, and ranks the candidates by the paper's criterion:
mAP@50 of small objects (COCO area convention, area < 32^2 px^2).

For every searched parameter it prints the selected value and the runner-up, with the gap
between them; a gap below the single-run noise of 0.61 points (Section 5.1.2) is marked * and
means the two values are statistically tied. The test split is never used for the ranking;
--also-test adds the test score of each candidate next to it, for reporting only (the last
column of Table A2).

Usage (from the repository root, in the environment of the detector the runs belong to):

  python train/select_hyperparams.py runs_loss_yolov12_results.json
  python train/select_hyperparams.py runs_loss_yolo26_results.json --around y26_beta100_alpha050_topk10
  python train/select_hyperparams.py runs_arch_yolov12_results.json --also-test

Per-parameter slices: a parameter is compared across the runs that agree with the centre run on
every other parameter. The centre is the best run on validation, or the run named by --around
(use it for one-factor-at-a-time searches, where the centre is the reference setting). Runs
without a "params" entry (the architecture sweeps) are ranked as a list.

Scores are cached per run in <run_dir>/coco_<split>.json, so a second call is instant; the
COCO ground truth of a split is built once from the YOLO labels (data/coco_gt_<split>.json).
Predictions are made image by image at confidence 0.001 (NMS IoU 0.7, at most 300 boxes), as in
Table A1; values can differ in the second decimal from the batch evaluator in original_scripts/.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "luggage_v6i.yaml"
IMG_SIZE = 640
NOISE = 0.61     # single-run standard error of a difference, points of small-object mAP@50
SMALL = 32       # COCO area convention: small < 32^2, large > 96^2 (paper, Section 3.2)
LARGE = 96
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =============================================================================
# ground truth and predictions in COCO format
# =============================================================================
def split_images(data_yaml, split):
    cfg = yaml.safe_load(open(data_yaml))
    base = Path(cfg.get("path", Path(data_yaml).parent))
    if not base.is_absolute():
        base = (Path(data_yaml).parent / base).resolve()
    key = {"val": "val", "test": "test"}[split]
    entry = cfg[key]
    img_dir = Path(entry) if Path(entry).is_absolute() else base / entry
    names = cfg["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"no images found in {img_dir}")
    return images, names


def label_path(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")   # .../images/... -> .../labels/...
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def coco_ground_truth(images, names, cache):
    if cache.exists():
        return json.load(open(cache))
    import cv2
    gt = {"images": [], "annotations": [],
          "categories": [{"id": int(k), "name": v} for k, v in names.items()]}
    ann_id = 1
    for img_id, img in enumerate(images, 1):
        h, w = cv2.imread(str(img)).shape[:2]
        gt["images"].append({"id": img_id, "file_name": img.name, "width": w, "height": h})
        lp = label_path(img)
        if not lp.exists():
            continue
        for line in lp.read_text().split("\n"):
            v = line.split()
            if len(v) < 5:
                continue
            c, xc, yc, bw, bh = int(v[0]), *map(float, v[1:5])
            bw, bh = bw * w, bh * h
            gt["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": c,
                                      "bbox": [xc * w - bw / 2, yc * h - bh / 2, bw, bh],
                                      "area": bw * bh, "iscrowd": 0})
            ann_id += 1
    json.dump(gt, open(cache, "w"))
    return gt


def predictions(weights, images, device):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    dets = []
    for img_id, img in enumerate(images, 1):
        r = model.predict(str(img), imgsz=IMG_SIZE, conf=0.001, iou=0.7, max_det=300,
                          device=device, verbose=False)[0]
        b = r.boxes
        for (x1, y1, x2, y2), s, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
            dets.append({"image_id": img_id, "category_id": int(c),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return dets


def coco_scores(gt, dets):
    """AP@50 and AP@50-95, overall and per COCO area bucket, in points."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else None
    if cd is None:
        return {}
    ev = COCOeval(cg, cd, "bbox")
    ev.params.areaRng = [[0, 1e10], [0, SMALL ** 2], [SMALL ** 2, LARGE ** 2], [LARGE ** 2, 1e10]]
    ev.params.areaRngLbl = ["all", "small", "medium", "large"]
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"]   # [iou, recall, class, area, maxdet]
    out = {}
    for a, lbl in enumerate(ev.params.areaRngLbl):
        at50 = p[0, :, :, a, -1]
        allt = p[:, :, :, a, -1]
        out[f"mAP50_{lbl}"] = round(float(np.mean(at50[at50 > -1])) * 100, 2) if (at50 > -1).any() else None
        out[f"mAP50-95_{lbl}"] = round(float(np.mean(allt[allt > -1])) * 100, 2) if (allt > -1).any() else None
    return out


def run_score(run_dir, split, data_yaml, device, gt_cache):
    run_dir = Path(run_dir)
    cache = run_dir / f"coco_{split}.json"
    if cache.exists():
        return json.load(open(cache))
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        return None
    images, names = split_images(data_yaml, split)
    gt = coco_ground_truth(images, names, gt_cache[split])
    s = coco_scores(gt, predictions(weights, images, device))
    s.update(split=split, small_px=SMALL, large_px=LARGE, weights=str(weights))
    json.dump(s, open(cache, "w"), indent=2)
    return s


# =============================================================================
# ranking
# =============================================================================
def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def param_slices(runs, centre):
    """For each parameter: the runs equal to the centre on every OTHER parameter."""
    keys = sorted({k for r in runs for k in r.get("params", {})})
    p0 = centre.get("params", {})
    for k in keys:
        same = [r for r in runs
                if all(r.get("params", {}).get(o, "stock") == p0.get(o, "stock") for o in keys if o != k)]
        best = {}
        for r in same:   # one run per value; if repeated, keep the better one
            v = r.get("params", {}).get(k, "stock")
            if v not in best or r["val"] > best[v]["val"]:
                best[v] = r
        if len(best) >= 2:
            yield k, sorted(best.items(), key=lambda kv: -kv[1]["val"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="+", help="<project>_results.json written by a sweep script")
    ap.add_argument("--data", default=str(DATA_YAML), help="data.yaml of LuggageDataset v6i")
    ap.add_argument("--around", help="name of the centre run for the per-parameter slices")
    ap.add_argument("--also-test", action="store_true", help="add the test score (reporting only)")
    ap.add_argument("--device", default="0", help='"0" GPU or "cpu"')
    ap.add_argument("--out", help="write the ranking to this JSON")
    args = ap.parse_args()

    gt_cache = {s: Path(args.data).with_name(f"coco_gt_{s}.json") for s in ("val", "test")}
    runs = []
    for path in args.results:
        for r in json.load(open(path)):
            if r.get("status") != "OK" or not r.get("run_dir"):
                if r.get("status") == "OK":
                    print(f"  skip {r['name']}: no run_dir in the results file (re-run the sweep "
                          f"script once, it fills it in, or add it by hand)")
                continue
            print(f"  {r['name']}", flush=True)
            v = run_score(r["run_dir"], "val", args.data, args.device, gt_cache)
            if not v or v.get("mAP50_small") is None:
                print(f"    no best.pt or no small-object score in {r['run_dir']}")
                continue
            row = {"name": r["name"], "params": r.get("params", {}), "val": v["mAP50_small"],
                   "val_all": v}
            if args.also_test:
                t = run_score(r["run_dir"], "test", args.data, args.device, gt_cache)
                row["test"] = t.get("mAP50_small") if t else None
            runs.append(row)
    if not runs:
        raise SystemExit("nothing to rank")

    runs.sort(key=lambda r: -r["val"])
    test_hdr = f"{'test (report)':>15}" if args.also_test else ""
    print(f"\n{'=' * 78}\n  ranking on VALIDATION, small-object mAP@50 (area < {SMALL}^2)\n{'=' * 78}")
    print(f"  {'run':<44}{'val small':>10}{test_hdr}")
    for r in runs[:30]:
        print(f"  {r['name']:<44}{fmt(r['val']):>10}" + (f"{fmt(r.get('test')):>15}" if args.also_test else ""))
    if len(runs) > 1:
        gap = runs[0]["val"] - runs[1]["val"]
        print(f"\n  selected: {runs[0]['name']}   runner-up {runs[1]['name']}  "
              f"(gap {gap:.2f}{' *' if gap < NOISE else ''})")

    centre = next((r for r in runs if r["name"] == args.around), runs[0]) if args.around else runs[0]
    table = []
    slices = list(param_slices(runs, centre))
    if slices:
        print(f"\n  per parameter, through {centre['name']}   (* = gap < {NOISE}: tied)")
        print(f"  {'parameter':<22}{'n':>3}{'selected (val)':>22}{'2nd best (gap)':>24}"
              + (f"{'test: best / selected':>26}" if args.also_test else ""))
        for k, ranked in slices:
            (v1, r1), (v2, r2) = ranked[0], ranked[1]
            gap = r1["val"] - r2["val"]
            mark = "*" if gap < NOISE else " "
            sel = f"{v1} ({fmt(r1['val'])})"
            second = f"{v2} ({gap:.2f}){mark}"
            line = f"  {k:<22}{len(ranked):>3}{sel:>22}{second:>24}"
            entry = {"parameter": k, "n": len(ranked), "selected": v1, "selected_val": r1["val"],
                     "second": v2, "second_val": r2["val"], "gap": round(gap, 2), "tied": gap < NOISE}
            if args.also_test:
                tb = max(ranked, key=lambda kv: kv[1].get("test") or -1)
                rep = f"{tb[0]} ({fmt(tb[1].get('test'))}) / {fmt(r1.get('test'))}"
                line += f"{rep:>26}"
                entry.update(test_best=tb[0], test_best_score=tb[1].get("test"), test_selected=r1.get("test"))
            print(line)
            table.append(entry)
    if args.out:
        json.dump({"criterion": f"val mAP50 small (area < {SMALL}^2)", "noise": NOISE,
                   "centre": centre["name"], "runs": runs, "parameters": table},
                  open(args.out, "w"), indent=2)
        print(f"\n  -> {args.out}")


if __name__ == "__main__":
    main()
