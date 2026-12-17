<!-- =====================================================================
     Unattended Luggage Detection — LuggageDataset v6i + enhanced YOLO models
     ===================================================================== -->

<h1 align="center">🧳 Unattended Luggage Detection with Enhanced YOLOv12s / YOLO26s & a Custom Dataset</h1>

<p align="center"><sub>Official repository for the paper <b>"Unattended Luggage Detection Using Enhanced YOLO Models and a Custom Dataset"</b><br>Constantin Catargiu & Iulian B. Ciocoiu — Faculty of Electronics, Telecommunications and Information Technology,<br>Gheorghe Asachi Technical University of Iași, Romania</sub></p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/e13235ef-b18c-4dce-9581-bafa0a2a11c4" width="30%" />
  <img src="https://github.com/user-attachments/assets/2055d337-f103-4d03-8238-9dbe1b9a0dfe" width="30%" />
  <img src="https://github.com/user-attachments/assets/0b9a794e-43f8-4bee-aef4-17c6908df486" width="30%" />
</p>

<p align="center">
  <a href="https://universe.roboflow.com/guns-detection-cvwjs/luggagedataset-24pgo/dataset/6">
    <img src="https://img.shields.io/badge/LuggageDataset_v6i-Roboflow-6706CE?style=for-the-badge&logo=roboflow&logoColor=white" alt="LuggageDataset v6i" />
  </a>
  <a href="../../releases/latest">
    <img src="https://img.shields.io/badge/Weights-GitHub_Release-2ea44f?style=for-the-badge&logo=github&logoColor=white" alt="Weights" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Models-YOLOv12s_·_YOLO26s-red?style=flat-square" />
  <img src="https://img.shields.io/badge/Focus-Small_Object_Detection-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/Speed-295_FPS_@_RTX_4090-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/Seeds-3_runs_·_mean±std-teal?style=flat-square" />
  <img src="https://img.shields.io/badge/Dataset-12,184_imgs_·_57,814_boxes-6706CE?style=flat-square" />
  <img src="https://img.shields.io/badge/Re--ID-OSNet-0aa5a5?style=flat-square" />
  <img src="https://img.shields.io/badge/Paper-Under_review-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Code_License-AGPL--3.0-informational?style=flat-square" />
</p>

---

## ⚡ TL;DR

> **What:** small-object-aware **YOLOv12s** and **YOLO26s** detectors for **luggage in fixed-camera surveillance** — where the mean box covers 0.53% of the frame — trained and tested on **LuggageDataset v6i** (**12,184 images / 57,814 boxes**, 3 classes) with a **leakage-free** cluster-based split, and an **owner-aware alarm pipeline** built on top.
>
> **How:** two axes per detector, under one rule — *every added refinement block starts as an identity mapping and every loss change reduces to the stock objective at its default values*, so all pretrained weights load unchanged (the stride-4 head, DySample and the removed stride-32 branch are the three structural exceptions). **Loss / assignment:** curriculum area weighting (YOLOv12s) and a flattened task-alignment exponent **β 6 → 1** (YOLO26s). **Architecture:** a stride-4 level **appended** with level-specific gated blocks (YOLOv12s), or **inserted** into the PAN with the stride-32 head removed and depth moved to the finest levels (YOLO26s, **−27.7% parameters**).
>
> **Result:** small-object mAP@50 **+3.44%** (YOLO26s) and **+2.85%** (YOLOv12s) — **9.5 and 11.0 standard errors** above a measured 3-seed noise floor. Custom YOLO26s runs at **295 FPS** on an RTX 4090. The alarm pipeline is evaluated on **14 public clips** (all three i-LIDS AVSS 2007 clips and all eleven ABODA videos), judged by inspection of the original videos: with the custom YOLOv12s it detects **11 of 12 abandonments** with one false alarm and names the right owner in 10 of the 11, and every failure is reported per clip together with its cause. And a finding worth knowing: **none of the mechanisms gives a clearly resolved gain on the other detector**.

> 📐 **Reading the numbers.** All metrics are percentages on the test split. **Δ columns are relative gains** over the baseline (e.g. 77.26 → 79.91 is **+3.44%**). Noise-floor quantities (σ, SE) are in **percentage points**: the same gain is +2.65 pp, i.e. 9.5 × SE = 0.28 pp.

<div align="center">

### 🔢 By the Numbers

<table>
<tr>
<td align="center" width="16%">

**12,184**
<br><sub>images</sub>

</td>
<td align="center" width="16%">

**57,814**
<br><sub>luggage boxes</sub>

</td>
<td align="center" width="16%">

**~21×**
<br><sub>more luggage annotations than the largest in-domain set</sub>

</td>
<td align="center" width="16%">

**+3.44%**
<br><sub>small-object mAP@50 · YOLO26s</sub>

</td>
<td align="center" width="16%">

**+2.85%**
<br><sub>small-object mAP@50 · YOLOv12s</sub>

</td>
<td align="center" width="16%">

**295**
<br><sub>FPS · custom YOLO26s</sub>

</td>
</tr>
<tr>
<td align="center">

**3**
<br><sub>classes</sub>

</td>
<td align="center">

**0**
<br><sub>near-duplicate pairs across splits</sub>

</td>
<td align="center">

**3 seeds**
<br><sub>per reported configuration</sub>

</td>
<td align="center">

**226**
<br><sub>runs in the search</sub>

</td>
<td align="center">

**11 / 12**
<br><sub>abandonments detected · 14 public clips</sub>

</td>
<td align="center">

**5 / 5**
<br><sub>abandonments, right owner · figure clips</sub>

</td>
</tr>
</table>

</div>

---

## 📚 Table of Contents

| | | |
|---|---|---|
| [🏆 Research Highlights](#-research-highlights) | [📖 Overview & Contributions](#-overview--contributions) | [🌍 1. Motivation](#-1-motivation) |
| [📦 2. Dataset](#-2-luggagedataset-v6i) | [🧬 2.3 Leakage-Free Split](#23-leakage-free-split) | [🧠 3. Method](#-3-method) |
| [🧾 3.8 Final Configuration](#38-final-configuration-at-a-glance) | [📏 4. Protocol & Noise Floor](#-4-experimental-protocol) | [📊 5. Results](#-5-results) |
| [🔁 5.5 Transfer Study](#55-cross-detector-transfer-no-resolved-gain) | [⚡ 5.6 Speed](#56-inference-speed) | [🚨 6. Alarm Pipeline](#-6-unattended-luggage-pipeline) |
| [🎬 6.5 Clip Gallery](#65-clip-gallery) · [💻 code](#126-unattended-luggage-pipeline) | [🔑 7. Key Findings](#-7-key-findings) | [🚧 8. Limitations](#-8-limitations) |
| [🧳 9. Released Models](#-9-released-models) | [📁 10. Repository](#-10-repository-structure) | [🔧 11. Installation](#-11-installation) |
| [🚀 12. Usage](#-12-usage) | [❓ 13. FAQ](#-13-faq) | [✅ 14. Reproducibility](#-14-reproducibility-checklist) |
| [🔒 15. Responsible Use](#-15-responsible-use) | [📖 16. Citation](#-16-citation) | [📜 License](#-license) · [📚 Resources](#-resources) |

---

<div align="center">

## 🏆 Research Highlights

</div>

Both detectors are modified along **two axes** — loss/assignment and architecture — and evaluated as a **2 × 2 ablation** (Base · Loss · Arch · A+L), each configuration trained with **3 seeds**. The combined model is best on the primary metric for YOLOv12s and statistically tied with the architecture alone on YOLO26s.

<table>
  <tr>
    <td align="center" colspan="2">
      <img width="95%" alt="Architectural modifications" src="docs/figures/fig03_architectures.png" />
      <br><sub>🏗️ <b>Figure 3.</b> (a) YOLOv12s + <code>ls_shift</code>: stride-4 branch <i>appended</i>, four heads, gated level-specific blocks. (b) YOLO26s + <code>p2dys-p234rich</code>: stride 4 <i>inserted</i> into the PAN, stride-32 head removed, depth 2 → 4 at P2/P3.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img width="100%" alt="Unattended-luggage pipeline" src="docs/figures/fig04_unattended_luggage_pipeline.png" />
      <br><sub>🚨 <b>Figure 4.</b> Detector → person & luggage trackers (separate identity spaces) → ownership (owner = a person, not a track id) → alarm logic.</sub>
    </td>
    <td align="center" width="50%">
      <img width="100%" alt="Share of frames with the abandoned bag detected" src="docs/figures/fig16_abandoned_bag_detection_share.png" />
      <br><sub>🎯 <b>Figure 16.</b> Share of frames in which each detector found the abandoned bag — while carried and while unattended.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img width="100%" alt="AVSS 2007 easy clip" src="docs/figures/fig10_avss2007_easy.png" />
      <br><sub>🎬 <b>Figure 10.</b> AVSS 2007 easy — the four detectors on the same frames.</sub>
    </td>
    <td align="center" width="50%">
      <img width="100%" alt="Annotated frames from LuggageDataset v6i" src="docs/figures/fig01_dataset_examples.png" />
      <br><sub>📦 <b>Figure 1.</b> Annotated frames from LuggageDataset v6i.</sub>
    </td>
  </tr>
</table>

<div align="center">

<table>
  <tr>
    <th align="center" colspan="3">📈 Test-set performance, baseline → combined model (mean over 3 seeds). Δ is <b>relative</b> to the baseline.</th>
  </tr>
  <tr>
    <th align="center">Metric</th>
    <th align="center">🔶 YOLO26s<br><sub>Base → Arch + Loss</sub></th>
    <th align="center">🔷 YOLOv12s<br><sub>Base → Arch + Loss</sub></th>
  </tr>
  <tr><td align="left">🔍 <b>mAP@50 small</b> <sub>(primary)</sub></td><td align="center">77.26 → <b>79.91</b> <sub>(+3.44%)</sub></td><td align="center">77.65 → <b>79.87</b> <sub>(+2.85%)</sub></td></tr>
  <tr><td align="left"><b>mAP@50</b></td><td align="center">80.25 → <b>83.01</b> <sub>(+3.45%)</sub></td><td align="center">80.72 → <b>82.60</b> <sub>(+2.32%)</sub></td></tr>
  <tr><td align="left"><b>mAP@50-95</b></td><td align="center">54.90 → <b>56.43</b> <sub>(+2.79%)</sub></td><td align="center">54.75 → <b>56.09</b> <sub>(+2.44%)</sub></td></tr>
  <tr><td align="left"><b>Precision</b></td><td align="center">81.28 → <b>84.00</b> <sub>(+3.35%)</sub></td><td align="center">80.60 → <b>83.00</b> <sub>(+2.97%)</sub></td></tr>
  <tr><td align="left"><b>Recall</b></td><td align="center">72.79 → <b>75.89</b> <sub>(+4.25%)</sub></td><td align="center">72.23 → <b>74.94</b> <sub>(+3.76%)</sub></td></tr>
  <tr><td align="left"><b>F1-score</b></td><td align="center">76.80 → <b>79.74</b> <sub>(+3.82%)</sub></td><td align="center">76.18 → <b>78.76</b> <sub>(+3.39%)</sub></td></tr>
  <tr><td colspan="3" align="center"><b>Size-specific mAP@50</b> <sub>(COCO area bins 32² / 96²)</sub></td></tr>
  <tr><td align="left">🔍 <b>Small</b></td><td align="center">77.26 → <b>79.91</b> <sub>(+3.44%)</sub></td><td align="center">77.65 → <b>79.87</b> <sub>(+2.85%)</sub></td></tr>
  <tr><td align="left">📦 <b>Medium</b></td><td align="center">86.60 → <b>88.59</b> <sub>(+2.30%)</sub></td><td align="center">87.65 → 87.42 <sub>(−0.26%)</sub></td></tr>
  <tr><td align="left">🟫 <b>Large</b></td><td align="center">81.82 → 80.83 <sub>(−1.21%)</sub></td><td align="center">82.93 → 82.79 <sub>(−0.17%)</sub></td></tr>
</table>

<table>
  <tr>
    <th align="center">⚙️ Parameters</th>
    <th align="center">⚡ Throughput (RTX 4090, FP16, batch 1)</th>
    <th align="center">🎯 Where the gains land</th>
  </tr>
  <tr>
    <td align="center">YOLO26s: 9.68 M → <b>6.99 M</b> <sub>(−27.7%)</sub></td>
    <td align="center">YOLO26s 341 → <b>295 FPS</b> · YOLOv12s 247 → <b>120 FPS</b></td>
    <td align="center"><b>Small objects</b> on both detectors · the <b>bag</b> class improves without changing rank</td>
  </tr>
</table>

<sub>🏁 <b>Best trade-off: custom YOLO26s</b> — the same small-object accuracy as the custom YOLOv12s (79.91 vs 79.87 mAP@50) at ~2.5× its frame rate. <b>Best for the alarm pipeline: custom YOLOv12s</b> — on the five figure clips it finds the carried bag in 91% of frames, which is what names the right owner.</sub>

</div>

---

## 📖 Overview & Contributions

Luggage left unattended in an airport hall, a railway station or a metro platform is both a security and an operational concern, and an operator watching dozens of feeds cannot sustain the attention reliable detection requires. The task is conventionally split into three stages — **detect** candidate luggage, **associate** each item with an owner, **decide** when the separation constitutes abandonment. The third stage has been standardized for twenty years; **the first has not**. In fixed-camera footage the camera is mounted high and looks down, so luggage occupies a tiny fraction of the frame, and every downstream stage inherits what the detector misses: an ownership rule cannot associate a bag that was never detected, and a dwell timer cannot run on a track that does not exist.

This repository accompanies the paper

> **Unattended Luggage Detection Using Enhanced YOLO Models and a Custom Dataset**
> Constantin Catargiu, Iulian B. Ciocoiu — *manuscript under review*

and attacks that first stage directly.

### 🎯 Contributions

1. 📦 **LuggageDataset v6i** — 12,184 images and 57,814 boxes of `backpack`, `bag` and `trolley` from fixed or quasi-static cameras in transport hubs and public spaces; about **21× the luggage annotations** of the largest annotated in-domain alternative; raw frames only, with no pre-generated augmented copies.
2. 🧬 **A leakage-free split** — near-duplicate frames clustered by perceptual hash before splitting, whole clusters assigned to one subset, audited: **zero near-duplicate pairs** between train, validation and test. The split is not camera-disjoint (the same fixed camera can appear at other moments in another subset). Both the split and the audit are released as scripts.
3. 🧠 **Small-object-aware detectors** — loss/assignment and architecture changes for **YOLOv12s** and **YOLO26s**, with every added refinement block initialized as an identity mapping, so all pretrained weights load unchanged.
4. 📏 **A measured noise floor** — every reported configuration trained **three times**; every gain stated in standard-error units; selection bias measured by re-running the four best configurations of an exploratory round, and single-draw maxima never reported.
5. 🔁 **A transfer study** — every mechanism tested on *both* detectors; none gives a clearly resolved gain on the other one, each failure is traced to a detail the training configuration hides, and the two central explanations are tested directly.
6. 🚨 **An owner-aware alarm pipeline** — the owner is a *person*, not a track number; evaluated on 14 clips (all three i-LIDS AVSS 2007 clips and all eleven ABODA videos), judged by inspection of the original videos, with every failure reported per clip together with its cause.
7. 🔓 **A complete release** — the six trained checkpoints, the final and the tried architecture configs, the patched code at pinned upstream commits, runnable scripts for the full hyperparameter grids, and the complete unattended-luggage pipeline.

### 🔖 Classes

<p>
  <img src="https://img.shields.io/badge/backpack-E67E22?style=flat-square" />
  <img src="https://img.shields.io/badge/bag-9B59B6?style=flat-square" />
  <img src="https://img.shields.io/badge/trolley-3498DB?style=flat-square" />
</p>

`bag` is the hard class by construction (semantically loose, the most wide boxes, the most bimodal size distribution) — see [§2.2](#22-object-size-and-shape) and [§5.4](#54-per-class-behavior).

---

## 🌍 1. Motivation

Three obstacles have kept the detection stage from being solved:

| Obstacle | Situation in the literature | Our response |
|---|---|---|
| **Inadequate benchmarks** | PETS 2006 and i-LIDS AVSS 2007 hold 7 and 3 sequences and are no longer reliably distributable; ABODA ships without annotations; IITP20 has no frame-level ground truth; the largest annotated in-domain set holds 2,760 luggage boxes from ~300 images | **LuggageDataset v6i**: 57,814 boxes from 12,184 images, with a leakage-free split |
| **Fragmented evaluation** | event-level counts, alarm-time error, frame- and pixel-level P/R, unqualified "accuracy"; alarm thresholds from 5 s to 60 s, IoU from 0.2 to 0.5 | standard COCO-style metrics, binned by object size, on a fixed test split |
| **No noise floor** | exactly one study in this literature reports run-to-run variance, while claimed gains are often below 1% mAP@50 | three seeds per configuration; every gain is reported in standard-error units |

---

## 📦 2. LuggageDataset v6i

<table>
  <tr><th align="left" width="210">📋 Property</th><th align="left">📊 Details</th></tr>
  <tr><td>🖼️ <b>Images / boxes</b></td><td><code>12,184</code> images · <code>57,814</code> boxes · 4.75 boxes per image · every image labelled</td></tr>
  <tr><td>🏷️ <b>Classes</b></td><td><code>backpack</code> · <code>bag</code> · <code>trolley</code></td></tr>
  <tr><td>🎥 <b>Sources</b></td><td>Fixed or quasi-static surveillance cameras in transport hubs and indoor public spaces; dominant resolution 640×360</td></tr>
  <tr><td>🌓 <b>Conditions</b></td><td>Elevated, oblique viewpoints · dense pedestrian traffic · bags occluded by their owners · daylit concourses to artificially lit interiors</td></tr>
  <tr><td>📐 <b>Object size</b></td><td>Mean box 39×55 px in a 640-px frame (0.53% of the image) · 35.8% of training boxes under 32 px on the longest side</td></tr>
  <tr><td>🧬 <b>Split</b></td><td>75 / 15 / 10, <b>leakage-free</b> (whole near-duplicate clusters per split, audited) — <a href="#23-leakage-free-split">details</a></td></tr>
  <tr><td>🧰 <b>Format</b></td><td>YOLO (<code>class x_center y_center width height</code>, normalized) · raw frames, no pre-generated augmented copies</td></tr>
  <tr><td>☁️ <b>Hosting</b></td><td><a href="https://universe.roboflow.com/guns-detection-cvwjs/luggagedataset-24pgo/dataset/6"><img src="https://img.shields.io/badge/Roboflow-LuggageDataset_v6i-6706CE?style=flat-square&logo=roboflow&logoColor=white" /></a> — use <b>version 6</b>, the one in the paper</td></tr>
</table>

<p align="center">
  <img src="docs/figures/fig01_dataset_examples.png" width="860" alt="Annotated frames from LuggageDataset v6i" />
  <br/><sub><b>Figure 1.</b> Annotated frames from LuggageDataset v6i — elevated, oblique viewpoints, dense pedestrian traffic, wide illumination range, and all three classes at very different scales in one frame.</sub>
</p>

Images come from **fixed or quasi-static surveillance cameras** in transport hubs and indoor public spaces. They capture the conditions the benchmark is built for: luggage occupying a small fraction of the frame, frequent occlusion of a bag by its own owner, illumination from daylit concourses to artificially lit interiors and screen-lit walls. The released images are **raw frames, with no pre-generated augmented copies**, and every metric is computed on unmodified test images; during training only the standard on-line augmentations of the Ultralytics pipeline are active (mosaic, HSV jitter, horizontal flip, scale and translation; [§4](#-4-experimental-protocol)). Every image is labelled; there are no background-only images and no missing label files.

### 2.1 Composition

| Split | Images | Instances | Boxes / image | Backpack | Bag | Trolley |
|---|---:|---:|---:|---:|---:|---:|
| Train | 9,138 (75%) | 41,823 (72.3%) | 4.58 | 11,338 (27.1%) | 9,268 (22.2%) | 21,217 (50.7%) |
| Validation | 1,827 (15%) | 9,819 (17.0%) | 5.37 | 2,623 (26.7%) | 1,994 (20.3%) | 5,202 (53.0%) |
| Test | 1,219 (10%) | 6,172 (10.7%) | 5.06 | 1,648 (26.7%) | 1,330 (21.6%) | 3,194 (51.8%) |
| **Total** | **12,184** | **57,814** | **4.75** | | | |

Class proportions agree across splits to within 1.9%. The dominant resolution is **640×360** (80.4% of training images), reflecting fixed-camera framing rather than a photographic mixture.

<table>
<tr>
<td width="50%">

```mermaid
pie showData
    title Boxes per class (57,814)
    "trolley" : 29613
    "backpack" : 15609
    "bag" : 12592
```

</td>
<td width="50%">

```mermaid
pie showData
    title Images per split (12,184)
    "Train (75%)" : 9138
    "Validation (15%)" : 1827
    "Test (10%)" : 1219
```

</td>
</tr>
</table>


### 2.2 Object size and shape

The mean box measures **39×55 px** in a 640-px frame — **0.53%** of the image area. Size by **maximum box side** (32 / 64 px), the quantity that decides how many stride-8 cells — and therefore anchors — a box spans:

| | Small (< 32) | Medium (32–64) | Large (> 64) |
|---|---:|---:|---:|
| Train | 14,959 (35.8%) | 16,398 (39.2%) | 10,466 (25.0%) |
| Validation | 3,669 (37.4%) | 4,034 (41.1%) | 2,116 (21.6%) |
| Test | 2,175 (35.2%) | 2,510 (40.7%) | 1,487 (24.1%) |
| *backpack (train)* | 3,699 (32.6%) | 4,600 (40.6%) | 3,039 (26.8%) |
| *bag (train)* | 3,499 (37.8%) | 3,267 (35.3%) | 2,502 (27.0%) |
| *trolley (train)* | 7,761 (36.6%) | 8,531 (40.2%) | 4,925 (23.2%) |

```mermaid
pie showData
    title Boxes by longest side (57,814)
    "Small < 32 px" : 20803
    "Medium 32-64 px" : 22942
    "Large > 64 px" : 14069
```


Per-class shape (training split; wide h/w < 0.8, tall h/w > 1.25):

| Class | n | Mean h/w | Wide | Square | Tall |
|---|---:|---:|---:|---:|---:|
| backpack | 11,338 | 1.47 | 1.2% | 23.8% | 74.9% |
| bag | 9,268 | 1.33 | **13.2%** | 36.0% | 50.8% |
| trolley | 21,217 | 1.68 | 5.5% | 17.6% | **76.9%** |

> **Bag is the hard class by construction.** It holds 48.5% of every wide box while being only 22.2% of instances, it is the only class with balanced shape bins, and it has the most bimodal size distribution (highest large share, lowest medium share). It is semantically loose — handbags, duffel bags, shopping bags, plastic bags — and it is the hardest class to detect at every size on both detectors.

Two size conventions are used and never mixed: dataset statistics and assignment diagnostics bin by **maximum side** at 32/64 px; detection metrics bin by **area** at the COCO edges 32² / 96² px², because that is what the evaluator computes. A 25×100 px trolley is *large* by side but *medium* by area.

Unlike the closest public alternative, the dataset is **not devoid of large objects** (25% of training instances exceed 64 px), so it can show whether a small-object method gains by sacrificing large ones.

### 2.3 Leakage-free split

Consecutive surveillance frames are near-identical: the camera is fixed and the same suitcase appears in hundreds of images that differ only by pedestrian motion. A split that assigns frames independently places the same scene in training and test, and the reported accuracy partly measures memorization — invisible in the usual sanity checks, because class proportions and size distributions still look correct. A memorizing baseline would also leave less headroom, so a per-frame split would make **every mechanism look less helpful**.

| Step | What happens | Why |
|:----:|---|---|
| 1️⃣ **Hash** | every frame → 64-bit difference hash (dHash) | cheap, robust near-duplicate fingerprint |
| 2️⃣ **Link** | pairs with Hamming distance ≤ 5 are linked | catches compression noise and small motion, keeps distinct scenes apart |
| 3️⃣ **Cluster** | union-find → connected components | near-identical frames always share a cluster (a cluster is a group of near-identical frames, not necessarily a whole scene or camera) |
| 4️⃣ **Assign** | whole clusters → one split, stratified greedy 75 / 15 / 10 on images and classes | no near-duplicate can cross a split boundary |
| 5️⃣ **Audit** | cross-split check | ✅ 0 clusters span splits · 0 cross-split near-duplicate pairs |

> 💻 **Code:** [`dataset_tools/make_leakagefree_split.py`](dataset_tools/make_leakagefree_split.py) builds the split (steps 1–4); [`dataset_tools/dataset_duplicate_audit.py`](dataset_tools/dataset_duplicate_audit.py) runs the audit (step 5) on any `data.yaml` — exact (MD5) and near-duplicate (dHash) pairs within each split, and every cross-split near-duplicate pair.

<p align="center">
  <img src="docs/figures/fig02_leakage_free_split.png" width="860" alt="Leakage-free splitting procedure" />
  <br/><sub><b>Figure 2.</b> The leakage-free splitting procedure. Step 1: each frame is reduced to a 64-bit difference hash; frames whose hashes differ in at most five bits are linked, and union-find groups mutually near-identical frames into clusters, so that near-identical frames always share a split. Step 2: each whole cluster is assigned to one split by a stratified greedy procedure, so no near-duplicate frame can cross a split boundary.</sub>
</p>

The threshold of 5 bits is small enough to keep visually distinct scenes apart and large enough to catch frames that differ only by compression noise and small motion. Because no cluster is ever divided, no near-duplicate frame can cross a split boundary *by construction*. The procedure is the one validated in our earlier work on weapon detection, applied unchanged. The grouping produced **3,412 clusters** from the 12,184 images: 1,958 (57%) are singletons, the mean cluster holds 3.6 images, the 90th percentile 9 and the largest 64, so no single scene dominates any split.

> ⚠️ **Not camera-disjoint.** Frames of the same fixed camera that differ in crowd, illumination or recording time usually exceed the 5-bit threshold and can land in different subsets, so the same viewpoint and background may appear in training and test. The test set is free of near-duplicate frames, but the reported metrics measure generalization to **unseen moments of the monitored scenes**, not to unseen cameras. The source material is internet video without camera metadata, so the number of distinct physical cameras cannot be established reliably.

**One documented drift:** the validation split contains systematically smaller boxes (35×49 px mean vs 40×56 px on test, ~23% smaller in area) and fewer large objects (21.6% vs 24.1%). All large-object results are therefore reported on **test only**.

**Annotation quality, licensing and privacy.** All luggage boxes were drawn manually by the first author, who then reviewed every image a second time for missing boxes, box placement and class labels; the second author audited a random sample of the images in the same way, and disagreements were resolved jointly. Because the second check was a sample audit rather than an independent second annotation pass, inter-annotator agreement was not measured as a statistic. Automated validation finds no out-of-range coordinates and no missing label files. The dataset is published on Roboflow under the **CC BY 4.0** licence, which covers the annotations; the images are frames of publicly available third-party YouTube videos whose copyright remains with their owners, redistributed for research purposes, and any image is removed on request. Only luggage is annotated: persons are not labelled, identified or analysed, and no attribute such as age, gender or ethnicity is inferred.

### 2.4 Comparison with existing benchmarks

| Dataset | Content | Size | Annotations | Event labels | Availability |
|---|---|---|---|:---:|---|
| PETS 2006 | railway station, 4 views | 7 sequences | trigger frames + calibration | ✓ | host offline |
| i-LIDS AVSS 2007 | metro platform, 1 view | 3 sequences | one event per sequence | ✓ | 3 of 8 clips |
| ABODA | indoor / outdoor / night / light switch | 11 videos | none | ✓ | GitHub |
| IITP20 | 58 videos, 3 difficulty tiers | 58 videos | folder-level only | — | label errors |
| CCTV-KD | airport + walkway, bird's-eye | ~300 images | 2,760 luggage / 6,414 persons | — | GitHub + Roboflow |
| **LuggageDataset v6i** | **fixed-camera public spaces** | **12,184 images** | **57,814 luggage, 3 classes** | — | **released** |

Against CCTV-KD, v6i provides **~21× the luggage annotations** (57,814 vs 2,760) from **~40× the distinct source images** (12,184 vs ~300), on three classes instead of one. CCTV-KD has person annotations and denser scenes (~20 objects per image vs 4.75), which we state openly. Neither dataset contains abandonment events: v6i is a **detection** benchmark and complements event benchmarks such as ABODA.

---

## 🧠 3. Method

### 3.1 Design rule: identity at initialization

Both detectors are modified along two axes — **loss/assignment** and **architecture** — under one rule: *every added refinement block must act as an identity mapping at initialization, so that all pretrained weights load unchanged*. Every new refinement block is a residual branch with a zero-initialized, per-channel gate

```math
y = x + \gamma \odot \mathcal{F}(x), \qquad \gamma\big|_{t=0} = 0,
```

and every loss change reduces to the original objective at its default value.

The identity property does **not** hold for the three structural changes: the new stride-4 head adds about 25.6k anchors (160×160) with randomly initialized predictions, DySample starts close to *bilinear* interpolation whereas the stock models upsample by nearest neighbour, and deleting the YOLO26s stride-32 branch removes predictions outright. For those, the network output differs from the baseline at epoch 0, and the comparison stays controlled because all variants share the same pretrained backbone and neck weights, the same data and the same training schedule.

### 3.2 Why the two detectors are treated differently

On paper their objectives are identical — BCE classification, CIoU box regression, a task-aligned assigner with α = 0.5 and β = 6, loss gains box = 7.5, cls = 0.5, dfl = 1.5. Three implementation details, invisible in the training configuration, make them behave differently:

| | YOLOv12s | YOLO26s |
|---|---|---|
| Box distribution | DFL, `reg_max = 16` | none, `reg_max = 1` |
| Third loss term | DFL over 16 bins | L1 on left/top/right/bottom distances ÷ image size |
| Assignment | one-to-many, k = 10 (+ NMS at inference) | **two** branches: o2m k = 10, o2o k = 7 → k₂ = 1 |
| Branch weighting | — | o2m 0.8 → 0.1, o2o 0.2 → 0.9 over training |
| Duplicate removal | NMS | argmax, **no NMS** |

### 3.3 Curriculum area weighting (YOLOv12s)

After assignment, the regression loss sums over positives weighted by their target score. Two things work against small objects at once: a large box collects more positives (9.79 vs 7.73 per ground truth, from a candidate pool 51× larger), and its IoU is *smoothly* informative, while for a 12×18 px bag a few pixels move IoU by tens of points. The optimizer fits the quiet, reliable large-object signal first and averages small objects away.

Each positive *j* is re-weighted by the inverse **linear** size of its box, on a schedule:

```math
w_j^{(t)} = \alpha(t)\,\hat{a}_j + \bigl(1-\alpha(t)\bigr)\,s_j,
\qquad
a_j = A_j^{-1/2},\quad
\hat a_j = \frac{a_j}{\max_{k \in \mathcal{P}} a_k}\, b_j,
```

```math
b_j = \begin{cases} \rho, & \sqrt{A_j}\,\sigma_j < p_{\text{small}} \\ 1, & \text{otherwise} \end{cases},
\qquad
\alpha(t) = \mathrm{clip}\Bigl(\alpha_{\text{s}}\,(1 - t/T) + \alpha_{\text{e}}\, t/T,\ \alpha_{\min},\ \alpha_{\max}\Bigr)
```

where $s_j$ is the summed target score, $A_j$ the box area in feature units at its level, and $\sigma_j$ that level's stride. Training starts **scale-dominant** and ends **score-balanced**, so the final epochs optimize the objective the model is evaluated on. The weight multiplies the CIoU and DFL terms; classification is untouched. Selected: $\alpha_\text{s}=0.7$, $\alpha_\text{e}=0.3$, $p_\text{small}=32$ px, $\rho=2.0$.

*Why $A^{-1/2}$ and not $A^{-1}$:* box areas span three orders of magnitude; $1/A$ lets the smallest instances dominate the batch and destabilizes training, while $A^{-1/2}$ scales with linear size and keeps the ratio bounded. Both were implemented — the square root was better.

### 3.4 Flattened task-alignment exponent (YOLO26s)

The task-aligned assigner scores every (ground truth, anchor) pair and builds the classification target from that score:

```math
m_{ij} = s_{ij}^{\,\alpha}\cdot u_{ij}^{\,\beta},
\qquad
\hat{t}_{ij} = \frac{m_{ij}\,\max_{j' \in \mathcal{P}_i} u_{ij'}}{\max_{j' \in \mathcal{P}_i} m_{ij'} + \epsilon}
```

The metric acts at three points: **selection** of the top-k anchors, **tie-break** in the one-to-one branch, and **target magnitude**. Consider two anchors with IoU 0.80 and 0.70. Raised to the sixth power they become 0.262 and 0.118 — a factor of 2.2. On a large box that gap is a real difference in localization; on a 12×18 px bag one pixel of displacement moves IoU by several points, so the same gap is mostly sampling noise, yet β = 6 amplifies it into confident distinctions and propagates them into the classification target.

**Modification: β 6 → 1** (selected from nine values in [0, 6]). The ranking is preserved — better-localized anchors still win — but margins are compressed. The prediction is specific: help where IoU is noisiest (small objects) and stay roughly neutral elsewhere. On YOLO26s the loss axis does help small objects (+1.35 points of mAP@50), while its effect on mAP@50-95 (−0.19 points) is below the noise floor and is not a sign of a localization trade-off. When a ground truth has exactly one positive — YOLO26's one-to-one branch — the target collapses to max *u*, so α and β cannot change the target magnitude there; they only change *which* anchor receives it.

### 3.5 Anchor supply — the bound on any loss change

Both loss mechanisms act on assignments that already exist. The number of anchor centers inside a w×h box at stride *s* is

```math
n(s) = \Bigl[\lfloor x_2/s - \tfrac12 \rfloor - \lceil x_1/s - \tfrac12 \rceil + 1\Bigr]_+ \cdot \Bigl[\lfloor y_2/s - \tfrac12 \rfloor - \lceil y_1/s - \tfrac12 \rceil + 1\Bigr]_+
```

Measured on the training labels:

| | Candidate centers | Positives | Budget k |
|---|---:|---:|---:|
| Small object | **12.90** (9.82 at stride 8, 2.46 at 16, 0.62 at 32) | 7.73 (60% of its pool) | 10 |
| Large object | 657.67 (51× more) | 9.79 | 10 |

The budget is **almost non-binding** for small objects: 38–42% of them hold fewer than k centers, rising to ~70% under mosaic augmentation. For those, every candidate is already a positive and no ranking change can alter the assignment. **Adding a stride-4 level raises a small object's pool to ~52 centers** — which motivates the architectural axis. At stride 32, small objects draw 0.01 positives per ground truth: the coarsest level does very little work on this dataset.

### 3.6 Architecture

<p align="center">
  <img src="docs/figures/fig03_architectures.png" width="940" alt="Architectural modifications for YOLOv12s and YOLO26s" />
  <br/><sub><b>Figure 3.</b> The two architectural modifications. (a) YOLOv12s: a stride-4 branch is <i>appended</i>, giving four detection heads, each with one gated refinement block. (b) YOLO26s: the stride-4 branch is <i>inserted</i> into the PAN, the stride-32 detection branch is removed and the two finest levels are deepened. Every colored refinement block is zero-gated, so it starts as an identity mapping.</sub>
</p>

**Shared: a stride-4 (P2) detection level** at 160×160, fused from the finest pyramid level and the stride-4 backbone feature — the only change that creates positives where no anchor existed. It adds only **0.09 M parameters** but ~315 MB of activations at batch 48, and raises anchors from 8,400 to 34,000.

**Content-aware upsampling (DySample)** replaces nearest-neighbor interpolation on the top-down path, predicting per-location sampling offsets:

```math
y_p = x\bigl(p/\rho + \Delta_p\bigr), \qquad \Delta_p = \tfrac{1}{2}\,\sigma\bigl(\mathcal{S}(x)\bigr) \odot \mathcal{O}(x) + p_0
```

with the scope branch zero-initialized and the offsets near zero, so upsampling starts close to bilinear interpolation. The stock models upsample by nearest neighbour, so this replacement is **not** output-preserving at initialization.

<table>
<tr>
<th width="50%">YOLOv12s — level-specific refinement</th>
<th width="50%">YOLO26s — level reallocation</th>
</tr>
<tr>
<td valign="top">

- P2 branch **appended**; rows 9–20 of the stock graph untouched, so pretrained neck weights stay aligned by name
- **Stride 4:** gated global context from average **and** max pooling — a 12-px dark blob is a bag, a shadow or a bin depending on its surroundings, and max pooling keeps the single salient activation that averaging erases

```math
\mathcal{F}(x) = \mathrm{MLP}\bigl([\,\bar{x}\,;\,\max_{H,W} x\,]\bigr)
```

- **Strides 8/16/32:** gated **dynamic snake convolution** (k = 9) whose taps accumulate offsets outward from the center, tracing the tall, oriented shape of trolleys (70.6% of boxes are tall)
- Applying either block at every level was tested and was worse than the split

</td>
<td valign="top">

- P2 branch **inserted** into the PAN — the bottom-up path is rebuilt through it, so stride-4 features inform the coarser predictions
- **Stride-32 detection branch removed**, stride-32 *backbone* retained: the top-down path still gets scene-wide context; only the vestigial predictions go
- Freed capacity **returned to the finest levels**: block repeats 2 → 4 at strides 4 and 8, where 75% of instances live
- **9.68 M → 6.99 M parameters (−27.7%)** while becoming deeper where it matters
- Repeat count 6 was inferior on every metric: 4 is a bracketed optimum, not the end of a trend

</td>
</tr>
</table>

### 3.7 Hyperparameter search

Every candidate value was trained once during the exploratory phase. In the first version of the study the candidates were ranked by small-object mAP@50 on the test split; for the revision the ranking was **repeated on the validation split** with the same criterion (paper Appendix A.4, Table A2), and the validation split selects the value used in the paper for **every** parameter. The last column gives the runner-up on validation and its gap Δ in points; **\*** marks Δ < 0.61, the single-run noise, i.e. a statistical tie.

| Parameter | Interval | Values trained | Selected | 2nd best on val (Δ) |
|---|---|---:|---|---|
| *Loss — curriculum weighting (YOLOv12s)* | | | | |
| $\alpha_\text{s}$ (start) | [0.6, 0.9] | 7 | 0.7 | 0.9 (0.21)\* |
| $\alpha_\text{e}$ (end) | [0.3, 0.5] | 4 | 0.3 | 0.4 (0.26)\* |
| area exponent | {A⁻¹, A⁻³ᐟ⁴, A⁻¹ᐟ²} | 3 | A⁻¹ᐟ² | A⁻³ᐟ⁴ (0.67) |
| $p_\text{small}$ (px) | [24, 36] | 5 | 32 | 36 (0.24)\* |
| ρ (boost) | [1.0, 2.5] | 7 | 2.0 | 2.5 (0.18)\* |
| *Loss — task alignment (YOLO26s)* | | | | |
| β | [0, 6] | 9 | 1.0 | 3.0 (0.14)\* |
| α | [0.25, 1.0] | 6 | 0.5 (default) | 1.0 (0.44)\* |
| β split (selection / target) | [1, 6] | 6 | not adopted | best variant (0.15)\* |
| β size-conditional | [1.5, 3.0] | 5 | not adopted | best variant (0.58)\* |
| k (top-k) | {7, 10, 12, 14} | 4 | default | 12 (0.22)\* |
| *Architecture* | | | | |
| P2 block repeats | {2, …, 6} | 5 | 4 | 3 (0.38)\* |
| P3 block repeats | {2, …, 6} | 5 | 4 | 2 (0.66) |
| snake kernel k | {3, 5, 7, 9} | 4 | 9 | 5 (0.94) |
| detection levels | {3, 4} | 2 | per detector | — |

- For **ten of the thirteen** parameters the runner-up is within single-run noise: these optima are flat, not sharply defined.
- The β surface is flat over [0, 3]: the gain for β = 1 should be read as "any value well below the default 6" rather than a tuned optimum.
- **Validation vs test** (paper Appendix A.4, Table A2). In every search the value selected on validation is also the best on test or within single-run noise of it; where test ranks a neighbouring value marginally higher (α<sub>s</sub> = 0.9 and ρ = 2.5 on YOLOv12s, by 0.28 and 0.29 points) the difference is below the 0.61-point threshold; the values used, 0.7 and 2.0, had been carried over from the search on the previous version of the dataset. Within each run the saved checkpoint is the one with the best validation fitness — the same rule for every candidate, which does not compare candidates with each other. Exploratory single-run scores only rank candidates within one search and are not comparable with the three-seed means of §5.

The loss grids and the architecture sweeps are provided as runnable scripts, and [`train/select_hyperparams.py`](train/select_hyperparams.py) performs the validation-split selection — see [§12.3](#123-sweeps).

### 3.8 Final configuration at a glance

| Component | 🔷 YOLOv12s (`ls_shift`) | 🔶 YOLO26s (`p2dys-p234rich`) |
|---|---|---|
| 🏛️ Backbone | stock YOLOv12s, unchanged | stock YOLO26s, unchanged (stride 32 kept, feeds the top-down path) |
| 🔎 Detection levels | strides **4 / 8 / 16 / 32** (P2 appended) | strides **4 / 8 / 16** (P2 inserted, stride-32 head removed) |
| ⬆️ Upsampling | DySample on the top-down path and P3 → P2 | DySample for P3 → P2 |
| 🧩 Level blocks | gated global context (avg + max pooling) at P2 · gated dynamic snake conv **k = 9** at P3–P5 | block repeats **2 → 4** at P2 and P3 |
| 📉 Loss / assignment | curriculum area weighting: α **0.7 → 0.3**, **A^-1/2**, p_small **32 px**, ρ **2.0** · assigner stock | task alignment **β = 1** (stock 6), α 0.5 · top-k 10 (one-to-one branch keeps 7 → 1) |
| 🧷 Initialization | official `yolov12s.pt`; every new block zero-gated | official `yolo26s.pt`; PAN rows remapped to the shifted graph |
| 🗂️ Config | [`configs/yolov12/yolov12s-lsshift.yaml`](configs/yolov12/yolov12s-lsshift.yaml) | [`configs/yolo26/yolo26-p2dys-p234rich.yaml`](configs/yolo26/yolo26-p2dys-p234rich.yaml) |
| 🔬 Tried variants | [`yolov12s_architectures.yaml`](configs/yolov12/yolov12s_architectures.yaml) — 9 more, each with what / why / outcome | [`yolo26s_architectures.yaml`](configs/yolo26/yolo26s_architectures.yaml) — 9 more |

---

## 📏 4. Experimental protocol

| | |
|---|---|
| Training | 70 epochs, 640×640, official pretrained checkpoints, mosaic disabled for the last 10 epochs |
| Optimizer | `optimizer=auto`: AdamW, lr 1.43 × 10⁻³, momentum 0.9 (YOLO26s) · SGD, lr 0.01, momentum 0.9 (YOLOv12s); learning rate not rescaled with batch size |
| Augmentation | stock Ultralytics on-line augmentation only: mosaic p = 1.0 (off for the last 10 epochs), HSV jitter (h 0.015, s 0.7, v 0.4), horizontal flip 0.5, scale ±0.5, translation ±0.1; mixup, copy-paste, rotation, shear, perspective and vertical flip off |
| Seeds | **3** per reported configuration (mean ± std): seeds 0, 1, 2; the YOLOv12s baseline and loss-only configurations were repeated with seed 0 (spread from non-deterministic CUDA kernels) |
| Hyperparameter selection | single exploratory runs, ranked by small-object mAP@50 on the **validation** split (§3.7) |
| Evaluation | full leakage-free test split — 1,219 images, 6,172 instances; confidence 0.001, NMS IoU 0.7 (YOLOv12s), at most 300 boxes; COCO-style AP (pycocotools, COCO area ranges); P, R and F1 at IoU 0.5 at the F1-optimal confidence |
| Checkpoint | best validation mAP (never lowest loss) |
| Hardware | NVIDIA RTX 4090 (24 GB), Intel Core i9-13900KF, 64 GB DDR5, CUDA 12.1, Python 3.10, PyTorch 2.1 (training), 2.5.1 (speed) |
| Search | 226 runs across both detectors, 14 loss and label-assignment mechanisms, a systematic architectural sweep |

The batch sizes of every reported configuration are in [`results/train_args/`](results/train_args) and §12.2; the batch-size confound of the architectural runs is bounded in the paper (Appendix A.3).

**Verification.** Every run asserts its own configuration at training time: the mechanism is read back from the live loss object, the fraction of transferred pretrained parameters is measured (the run aborts below a threshold), and every mechanism not under test is passed explicitly in its *off* state.

**Noise floor.** Run-to-run variability is measured, not assumed:

```math
\mathrm{SE} = \sigma\sqrt{\tfrac{2}{n}} \ \ \text{(n-seed mean vs n-seed mean)},
\qquad
\mathrm{SE} = \sigma\sqrt{1 + \tfrac{1}{n}} \ \ \text{(single run vs mean)}
```

Three noise quantities are used, for three different comparisons (all in points of small-object mAP@50):

| Quantity | Value | Used for |
|---|---|---|
| σ pooled over nine groups of repeated YOLO26s exploratory runs (three of three runs, six of two; df = 12) | **0.43** → single run vs single run: SE = σ√2 = **0.61** | the single-run comparisons (search, transfer) |
| σ pooled over the three seeds of the four reported configurations (df = 8) | **0.34** (YOLO26s) · **0.25** (YOLOv12s) → three-seed means: SE = σ√(2/3) = **0.28** · **0.20** | Tables of §5 |
| test-set sampling: 2,000 bootstrap replicates of the test clusters (whole clusters drawn together) | see the paper, §5.1.2 | headline gains |

A difference above **2 SE** (0.56 / 0.40 points) is called *resolved*, between 2 and 3 SE *suggestive*, above 3 SE an *effect*. Applied to several metrics without multiple-comparison correction, the 2 SE rule is a **screening criterion, not a formal significance test**; the headline gains (9.5 and 11.0 SE) are far above any of these thresholds, and their bootstrap intervals over the test clusters exclude zero.

**Selection bias.** Re-running a configuration that had won an exploratory round regressed by **−0.55 points** on average across four repeats, and no repeat exceeded its original draw. Single-draw maxima are therefore never reported as results.

---

## 📊 5. Results

### 5.1 Main results (mean ± std over three seeds)

<table>
<tr><th rowspan="2">Metric</th><th colspan="5">YOLO26s</th><th colspan="5">YOLOv12s</th></tr>
<tr><th>Base</th><th>Loss</th><th>Arch</th><th>A+L</th><th>Δ</th><th>Base</th><th>Loss</th><th>Arch</th><th>A+L</th><th>Δ</th></tr>
<tr><td><b>mAP@50 small</b></td><td>77.26 ±0.23</td><td>78.61 ±0.46</td><td>79.83 ±0.16</td><td><b>79.91 ±0.42</b></td><td><b>+3.44</b></td><td>77.65 ±0.15</td><td>77.93 ±0.26</td><td>78.79 ±0.27</td><td><b>79.87 ±0.29</b></td><td><b>+2.85</b></td></tr>
<tr><td>mAP@50</td><td>80.25 ±0.29</td><td>81.45 ±0.30</td><td>82.37 ±0.21</td><td>83.01 ±0.39</td><td>+3.45</td><td>80.72 ±0.20</td><td>81.21 ±0.12</td><td>82.12 ±0.25</td><td>82.60 ±0.21</td><td>+2.32</td></tr>
<tr><td>mAP@50-95</td><td>54.90 ±0.18</td><td>54.71 ±0.19</td><td>56.61 ±0.23</td><td>56.43 ±0.18</td><td>+2.79</td><td>54.75 ±0.15</td><td>54.55 ±0.05</td><td>56.42 ±0.07</td><td>56.09 ±0.21</td><td>+2.44</td></tr>
<tr><td>Precision</td><td>81.28 ±0.32</td><td>82.21 ±0.11</td><td>83.26 ±0.25</td><td>84.00 ±0.31</td><td>+3.35</td><td>80.60 ±0.30</td><td>81.96 ±0.41</td><td>83.12 ±0.17</td><td>83.00 ±0.29</td><td>+2.97</td></tr>
<tr><td>Recall</td><td>72.79 ±0.19</td><td>74.01 ±0.11</td><td>75.98 ±0.31</td><td>75.89 ±0.31</td><td>+4.25</td><td>72.23 ±0.42</td><td>73.78 ±0.19</td><td>74.11 ±0.37</td><td>74.94 ±0.39</td><td>+3.76</td></tr>
<tr><td>F1</td><td>76.80 ±0.25</td><td>77.89 ±0.11</td><td>79.46 ±0.28</td><td>79.74 ±0.24</td><td>+3.82</td><td>76.18 ±0.27</td><td>77.66 ±0.08</td><td>78.36 ±0.28</td><td>78.76 ±0.35</td><td>+3.39</td></tr>
</table>

<sub>Loss = loss/assignment change only · Arch = architectural change only · A+L = both · Δ = percentage gain of A+L over the baseline.</sub>

- The headline gains are **+2.65 points (9.5 SE)** on YOLO26s and **+2.22 points (11.0 SE)** on YOLOv12s — far above the noise floor.
- **YOLOv12s:** the combined configuration is best on the primary metric. The curriculum loss **on its own is a null result** (+0.28 points against a 0.40-point threshold), yet on top of the architecture it adds **+1.08 points** (78.79 → 79.87, 5.4 SE): it helps only together with the stride-4 level, which raises a small object's candidate pool from 12.9 to ~52 and gives the weighting something to redistribute (a hypothesis consistent with §3.5, not a tested result).
- **YOLO26s:** adding β = 1 to the architecture is **null on small-object mAP@50** (79.91 vs 79.83) and mixed elsewhere — it raises overall mAP@50 (+0.64) and precision (+0.74), while the architecture alone is equal or better on mAP@50-95, recall, the small-object recall ceiling and large objects. **The architecture alone is an equally valid recommendation for YOLO26s**; the choice depends on whether overall precision or localization quality matters more.
- The mAP@50-95 change of the loss axis on its own (−0.19 points on YOLO26s, −0.20 on YOLOv12s) is below the noise floor and should not be read as a trade-off.
- **The same picture on the validation split** (paper Table A3, the same three runs, no retraining): the custom configurations gain **2.49 points** (YOLO26s) and **2.13 points** (YOLOv12s) over their baselines, against 2.65 and 2.22 on test; the four configurations keep the same order, the loss alone stays null on YOLOv12s (+0.29) and the combination stays tied with the architecture alone on YOLO26s (79.20 vs 79.12).

  | Small-object mAP@50 | Base | Loss | Arch | A+L |
  |---|---:|---:|---:|---:|
  | YOLOv12s, validation | 77.02 ±0.19 | 77.31 ±0.24 | 78.10 ±0.22 | 79.15 ±0.27 |
  | YOLOv12s, test | 77.65 ±0.15 | 77.93 ±0.26 | 78.79 ±0.27 | 79.87 ±0.29 |
  | YOLO26s, validation | 76.71 ±0.25 | 77.98 ±0.41 | 79.12 ±0.19 | 79.20 ±0.36 |
  | YOLO26s, test | 77.26 ±0.23 | 78.61 ±0.46 | 79.83 ±0.16 | 79.91 ±0.42 |
- **Which component carries the gain** (paper Appendix A.5, three seeds per variant): on YOLOv12s the stride-4 level is the largest single contributor, and of the refinement blocks only the snake convolution is resolved on its own; on YOLO26s most of the gain appears when the stride-4 level is combined with content-aware upsampling, and the level reallocation adds a further, smaller step at lower cost.
- **Against simpler alternatives** (paper Appendix A.6): higher input resolution (960 px) is the strongest one. On YOLO26s the proposed configuration matches the 960-px baseline on small objects at about half its computation; on YOLOv12s the 960-px baseline is both more accurate and faster than the proposed 640-px configuration, so a larger input is the better option there when the input size can be changed. At 960 px the modifications still add about one point. Tiled inference (SAHI), the medium model variants and two other detector families (YOLO11s, RT-DETR-L) all gain less on small objects.

```
mAP@50 change, combined model vs baseline, by object size (relative %; ▒ = loss)

🔶 YOLO26s
  🔍 Small            +3.44%  ██████████████████████████████████
  📦 Medium           +2.30%  ███████████████████████
  🟫 Large            -1.21%  ▒▒▒▒▒▒▒▒▒▒▒▒

🔷 YOLOv12s
  🔍 Small            +2.85%  ████████████████████████████
  📦 Medium           -0.26%  ▒▒▒
  🟫 Large            -0.17%  ▒▒
```

<sub>Gains concentrate on small objects — the primary metric and, with medium objects, 75% of the instances. The large-object cost belongs to the <i>combination</i>, not to the architecture alone (§5.3).</sub>


### 5.2 Training dynamics

<p align="center">
  <img src="docs/figures/fig06_yolo26s_loss_curves.png" width="49%" alt="YOLO26s loss components" />
  <img src="docs/figures/fig07_yolov12s_loss_curves.png" width="49%" alt="YOLOv12s loss components" />
  <br/><sub><b>Figures 6–7.</b> Loss components, baseline vs custom — YOLO26s (left, third term is the L1 surrogate) and YOLOv12s (right, a genuine 16-bin DFL).</sub>
</p>

The two detectors overfit in different terms and on different timescales. On **YOLO26s** both regression terms fall for essentially the whole schedule (validation box minimum at epoch 57, L1 at 60). On **YOLOv12s** the validation box and DFL losses bottom out near **epoch 18** and climb for the remaining fifty epochs while mAP@50 keeps improving until ~epoch 60 — the regression head overfits long before the detector stops gaining. This is why checkpoints are always selected on validation mAP, never on loss.

### 5.3 Performance by object size

| | | **YOLO26s** | | | | | **YOLOv12s** | | | | |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Size** | **Metric** | Base | L | A | A+L | Δ | Base | L | A | A+L | Δ |
| **Small** (< 32²) | mAP@50 | 77.26 | 78.61 | 79.83 | 79.91 | **+3.44** | 77.65 | 77.93 | 78.79 | 79.87 | **+2.85** |
| | mAP@50-95 | 50.64 | 50.50 | 52.85 | 52.82 | +4.31 | 49.88 | 49.66 | 51.65 | 51.60 | +3.45 |
| | Precision | 77.31 | 78.25 | 80.06 | 80.97 | +4.73 | 76.81 | 79.08 | 81.07 | 80.06 | +4.24 |
| | Recall | 72.10 | 72.59 | 74.57 | 74.20 | +2.91 | 70.29 | 71.16 | 71.25 | 73.67 | +4.82 |
| | F1 | 74.62 | 75.32 | 77.22 | 77.44 | +3.78 | 73.40 | 74.91 | 75.85 | 76.74 | +4.54 |
| **Medium** (32²–96²) | mAP@50 | 86.60 | 87.26 | 87.28 | 88.59 | +2.30 | 87.65 | 87.54 | 87.78 | 87.42 | −0.26 |
| | mAP@50-95 | 65.46 | 65.38 | 66.08 | 66.16 | +1.07 | 65.12 | 64.46 | 65.65 | 64.49 | −0.98 |
| | F1 | 84.90 | 85.36 | 86.75 | 87.29 | +2.82 | 84.41 | 85.13 | 85.99 | 85.20 | +0.93 |
| **Large** (> 96²) | mAP@50 | 81.82 | 81.85 | 83.26 | 80.83 | −1.21 | 82.93 | 82.63 | 84.68 | 82.79 | −0.17 |
| | mAP@50-95 | 60.54 | 59.87 | 60.84 | 59.49 | −1.73 | 57.62 | 58.67 | 60.52 | 59.90 | +3.94 |
| | F1 | 78.13 | 79.81 | 84.01 | 79.02 | +1.14 | 79.11 | 81.74 | 82.80 | 80.58 | +1.86 |

- **Gains concentrate on small objects**, which together with medium objects make up 75% of instances.
- **Same F1 gain, different route:** YOLO26s gets there by becoming more *selective* (small-object precision +4.73%, recall +2.91%) — the trace of one-to-one assignment; YOLOv12s by *finding more objects* (precision +4.24% and recall +4.82% together) — the trace of NMS.
- **The large-object cost belongs to the combination, not the architecture.** Alone, the architecture keeps large-object mAP@50-95 on YOLO26s (+0.51%) and improves it markedly on YOLOv12s (+5.03%); adding the loss axis on top gives back 2.43 (YOLO26s) and 1.89 (YOLOv12s) points of large-object mAP@50.
- **Why no per-cell maxima.** Each column is one configuration evaluated at all sizes. Picking the best of N = 174 YOLO26s runs on large-object mAP@50 (σ = 2.258) is expected to exceed the mean by ~7.25% from noise alone — more than the 5.20% gap to the campaign maximum. Reporting per-cell maxima would tabulate selection bias.

### 5.4 Per-class behavior

<p align="center">
  <img src="docs/figures/fig08_yolov12s_confusion_matrices.png" width="49%" alt="YOLOv12s confusion matrices, baseline (top) and custom (bottom)" />
  <img src="docs/figures/fig09_yolo26s_confusion_matrices.png" width="49%" alt="YOLO26s confusion matrices, baseline (top) and custom (bottom)" />
  <br/><sub><b>Figures 8–9.</b> Row-normalized confusion matrices on the test split, for all objects and per size: YOLOv12s (left) and YOLO26s (right), baseline on top, custom below.</sub>
</p>

**Bag is the hardest class overall, by a wide margin** — small-object AP@50 of 67.8% (YOLO26s) and 67.5% (YOLOv12s) against 85.5% and 87.6% for trolley. The ordering trolley > backpack > bag holds in all 16 small- and medium-object cells (two detectors, baseline and custom, AP@50 and AP@50-95), but not for large objects, where bag even has the highest AP@50-95 of the three classes. The assignment diagnostics show per-class behavior essentially uniform at strides 8 and 16, so the deficit is **not** a matter of anchor supply and cannot be repaired by a stride-4 level or an assignment exponent. Both custom models improve it on small objects (67.8 → 70.5 on YOLO26s, 67.5 → 70.8 on YOLOv12s) without changing its rank: the gap to trolley stays 17–18 points.

**A scoring problem, not a proposal problem.** Re-scoring a baseline YOLO26s run at confidence 0.001 (match at IoU ≥ 0.5): **68.3%** of the bag instances are detected at the default confidence of 0.25, **26.8%** have a correct box scored below 0.25, and only **4.9%** have no correct box at any confidence (4.1% for backpack, 2.7% for trolley). Confusion between the luggage classes stays at 3.9–4.9% across 81 YOLO26s runs, while bag is missed as background in 24.4% of cases (median) against 12.7% for trolley. Splitting bag into visually coherent sub-classes and adding hard negatives (clothing, bins, shadows) are the two refinements of the benchmark this suggests.

On YOLO26s the large-object AP@50-95 of the combined configuration falls only for bag (68.9 → 66.4), while backpack and trolley gain +2.1 and +2.3 points; at AP@50 the largest large-object drop is trolley's (76.8 → 70.5). Full per-class, per-size tables: paper Appendix A.7.

<p align="center">
  <img src="docs/figures/figA2_bag_failure_cases.png" width="860" alt="Typical failure cases of the bag class" />
  <br/><sub><b>Figure A2.</b> Typical failure cases of the bag class on the test split (baseline YOLO26s, threshold 0.25). Missed at the threshold: (a) a dark bag against dark clothing has no box at any confidence, (b) for a white tote held at the side the best box scores only 0.02, (c) a distant 9 × 11 px bag is boxed only as backpack at 0.16. Low confidence: (d) a bag held against the body is found only at 0.19. Wrong class: (e) a bag worn on the back is predicted as backpack, (f) a bag on a suitcase is merged with it into a trolley. Wrong box: (g) occluded by its carrier, the box drifts onto the body (IoU 0.43), (h) for a translucent shopping bag it covers only the handles (IoU 0.32). Ground truth green, predictions red, predictions below the threshold dashed orange.</sub>
</p>

The class confusions of (e)–(f) lower the per-class AP but not the event-level result, because the alarm pipeline treats the three classes alike.

### 5.5 Cross-detector transfer: no resolved gain

Each modification evaluated on the detector it was developed for (*own*) and on the other one (*other*) — relative change (%) in small-object mAP@50 over that detector's baseline. All *other* entries are single runs against the matched-batch baseline, so the single-run error of 0.61 points applies:

| Axis | Modification | Own | Other |
|---|---|---:|---:|
| Loss | Curriculum area weighting (YOLOv12s) | null (+0.36) | null |
| Loss | Alignment exponent β = 1 (YOLO26s) | **+1.75** | +0.32 |
| Architecture | Full architecture (YOLOv12s) | **+1.47** | +0.66¹ |
| Architecture | Full architecture (YOLO26s) | **+3.33** | +0.56 |

<sub>¹ For this row *other* is the global-context block alone ported to the stock YOLO26s graph, not the full YOLOv12s design; on YOLOv12s that block is itself below the resolution limit, so the row says little about the full design.</sub>

None of the four transfers gives a resolved gain on the primary metric (at most +0.66%, against +1.47% to +3.33% on the own detector), and two do damage that metric hides: the YOLO26s level reallocation costs YOLOv12s **6.1%** of large-object mAP@50 (9.6% at strict IoU), and β = 1 costs YOLOv12s 0.9% of mAP@50-95. Taken across all metrics, the YOLO26s configuration loses 20 of 24 matched-batch comparisons on YOLOv12s; the four it wins are exactly those its mechanism predicts. The *mechanism signatures* transfer faithfully; the *net benefits* do not. Each failure traces back to the implementation table of §3.2:

- **Area weighting needs a DFL** *(tested directly)*. On YOLOv12s the weight multiplies a DFL that is anchor-relative and scale-free, so re-weighting by object scale genuinely redistributes gradient. YOLO26s substitutes an image-normalized L1 term with constant gradient magnitude regardless of box size — a scale-relative weighting has little to redistribute in a scale-absolute loss.
- **β matters only without NMS** *(tested directly)*. On YOLOv12s a small object holds ~7.7 positives and NMS pools their predictions — it launders a noisy ranking. YOLO26s's one-to-one branch picks exactly one anchor by argmax, with no NMS to revise it, and its weight rises from 0.2 to 0.9 over training, so β's choices dominate exactly when the decision boundary is set. The precision/recall exchange appears in **95%** of qualifying YOLO26s configurations and only **37%** of YOLOv12s ones.
- **Removing stride 32 hurts YOLOv12s large objects.** A YOLOv12s anchor expresses each edge as a 16-bin distribution in feature cells, so a stride-16 anchor reaches at most 16 × 16 = 256 px; stride 32 reaches 512. YOLO26s regresses offsets directly and has no such range limit. (Our leading hypothesis, consistent with the sharp loss at strict IoU.)
- **Global context needs a selection stage to pay off** *(hypothesis)*. The YOLOv12s global-context block, ported to YOLO26s, scored +0.51 points on the stock graph and +0.01 once P2 + DySample were present — below the shared change it was added to. The snake-convolution block was not evaluated alone on YOLO26s.

**Direct tests of the two central explanations** (paper Appendix A.9, three seeds each): restricted to its one-to-many head with NMS, YOLO26s **no longer benefits from β = 1**; and the four-level YOLOv12s architecture trained with `reg_max = 1` (direct regression, L1 term) **no longer benefits from curriculum weighting**. Both effects disappear when the implementation detail they are attributed to is removed. The explanations of the architectural transfers remain hypotheses.

> **Practical consequence.** A small-object mechanism validated on one detector should not be expected to carry to another — even one from the same family, trained on the same images at the same resolution: the choice should follow the design of the detection head (distributional vs direct box regression, NMS vs one-to-one assignment) rather than the family name. This caution applies to our own results too — one dataset, two small models, mostly small differences — so they argue for testing small-object mechanisms on more than one detector, not that such mechanisms never transfer.

### 5.6 Inference speed

RTX 4090, batch 1, 640×640, FP16, median over 500 test images, pre- and post-processing included:

| Model | GFLOPs | Latency | FPS |
|---|---:|---:|---:|
| YOLOv12s baseline | 19.3 | 4.05 ms | 247 |
| YOLOv12s custom | 32.1 | 8.32 ms | 120 |
| YOLO26s baseline | 20.5 | 2.93 ms | 341 |
| **YOLO26s custom** | **23.5** | **3.39 ms** | **295** |

The custom YOLO26s adds only 15% compute (the stride-4 level is partly paid for by the removed stride-32 branch); the custom YOLOv12s roughly halves the frame rate. On four of the evaluation clips (5,683 frames, 640×480 to 720×576 px), the YOLOv12s luggage detector runs at 227 / 116 FPS (baseline / custom), or **202 / 109 FPS including video decoding** — even the slowest detector in the study is **3.5–3.9× faster than real time**.

> **Best trade-off: custom YOLO26s** — the same small-object accuracy as the custom YOLOv12s (79.91 vs 79.87 mAP@50) at **~2.5× its frame rate** and 27.7% fewer parameters.

---

## 🚨 6. Unattended-luggage pipeline

> 💻 **The pipeline code is in [`pipeline/`](pipeline)** — run it on your own videos or reproduce the evaluation below ([§12.6](#126-unattended-luggage-pipeline)).

<p align="center">
  <img src="docs/figures/fig04_unattended_luggage_pipeline.png" width="900" alt="Unattended-luggage pipeline" />
  <br/><sub><b>Figure 4.</b> A YOLOv12 or YOLO26 detector provides person and luggage boxes in every frame, tracked in separate identity spaces. The ownership stage binds each bag to a <i>person</i> rather than to a track number, and the alarm logic runs one dwell clock per bag. Every decision is written to a per-frame log, so a raised alarm can be replayed against the evidence that produced it. Only the luggage detector is fine-tuned; the person detector is a pre-trained COCO model.</sub>
</p>

The alarm rule is the conventional one — a bag becomes unattended when its owner is farther than a threshold and raises an alarm after a dwell time. What makes it work in a crowd is **keeping the identities it depends on**: nearly every failure we observed was a person re-born under a new number after an occlusion, a number handed to a passer-by, or a bag given to a bystander. The pipeline is built around one question: *which physical person is this, and is it still the owner?*

All timers run on **video time** (1/fps per frame), so every run is exactly reproducible, and all distances are in **person-heights *h*** — the pixel distance between a person's feet and the base of the object, divided by that person's box height. Since a box height is the image size of a ~1.7 m person at that spot, **1 h ≈ 1.7 m anywhere in the image** and one threshold holds near and far from the camera.

### 6.1 Keeping person identities

<p align="center">
  <img src="docs/figures/fig05_tracking_identity_rules.png" width="860" alt="Rules that keep a person's number through a crossing" />
  <br/><sub><b>Figure 5.</b> (a) A passer-by hides a person and only a fragment of the hidden person is detected; the fragment lies inside that person's recent box, so only their track may take it. (b) A box that no track took must fail three tests before it becomes a new person.</sub>
</p>

- Boxes are matched to tracks **in order of certainty** — mutual best overlaps first, then Hungarian assignment by recency, under tight distance and size gates.
- **Weak detections** (confidence ≥ 0.10) may keep a track alive but never start one.
- **Fragment rule** — a box lying ≥ 70% inside a person seen in the last second goes only to that person (most identity swaps come from head-and-shoulders boxes during crossings).
- **Lost identities** are recovered for up to 26 s with **OSNet** embeddings (AUC 0.92 on the footage, against 0.75 for a color histogram); border-cut boxes may never revive an identity.

### 6.2 Ownership: the owner is a person, not a track number

Standing near a bag is weak evidence in a crowd; **walking with it is strong evidence**. For every person–bag pair the pipeline accumulates an ownership score

```math
E_p \leftarrow E_p\,e^{-\Delta t/30\,\mathrm{s}} + \Delta t\Bigl[\mathbf{1}(d_p \le 1.5h)\Bigl(1 - \frac{d_p}{3h}\Bigr) + 5\cos\theta_p\,\mathbf{1}(\text{carrying})\Bigr]
```

where $d_p$ is the person-to-bag distance, $\theta_p$ the angle between their directions of motion, and *carrying* means the person is within 1.0 h of the moving bag, moving in the same direction (within ~45°) at a similar speed (within a factor of 2). The owner is elected after the bag's first 2 s; afterwards **only someone seen carrying the bag can take it over**. Because no tracker keeps every number on the right person, each bag also stores a description of its owner (appearance, last position, last whole-body box), used by three rules:

- **Verification** — the number holding the owner role must keep looking like the owner.
- **Split rule** — a new number appearing on the owner's last whole-body box while the old number moves away *is* the owner.
- **Newborn-only hand-over** — when the owner simply vanishes, only a number born around that moment may inherit the bag.

### 6.3 Alarm triggering

A standing bag becomes **unattended** when its owner is more than 2.5 h away, or hidden for 4 s after being seen near it. After **10 s** on the clock it raises a latched alarm. The clock runs only while the bag itself is visible. A person counted as back must stay within 2.0 h for 1.5 s before the clock resets (**confirmed return**) — until then the clock is paused, so a track number that jumps onto a passer-by for one frame cannot erase an observed departure. Each alarm carries a confidence from its evidence (bag still and visible, owner watched leaving, clear election) to rank alarms for review.

| Parameter | Value | Role |
|---|---|---|
| Owner / away / return radius | 1.5 *h* / 2.5 *h* / 2.0 *h* | candidate owner / clock starts / return must hold |
| Election / dwell / grace / return | 2 s / 10 s / 4 s / 1.5 s | owner elected / alarm / owner hidden / return confirmed |
| Fragment rule | 70% inside, < 1 s | a piece belongs to the person it lies in |
| Split rule | IoU ≥ 0.40, within 1 s | new number on the owner's last whole-body box |
| OSNet thresholds | 0.51 / 0.62 / 0.66 | re-take a track / revive an identity / move a bag |

All thresholds were set on the development clip (AVSS 2007 medium). The PETS 2006 / AVSS protocol uses **3 m and 30 s** instead of 2.5 *h* and 10 s, so our alarm times are not directly comparable with published ones; `--rule pets` runs the pipeline with the standard rule (3 m = 1.76 *h*, 30 s).

**Where the distance rules can fail.** Normalizing by person height assumes upright pedestrians of roughly 1.7 m and a camera elevation at which a person's image height is a usable local scale; strong camera tilt, seated or partly visible people and very low resolution make it noisy. The carrying evidence cannot separate an owner from a companion who walks closely beside him at the same speed and direction, and dense crossing crowds multiply such pairs. Two parts of the design limit the effect: border-cut boxes may not revive a lost identity, and an alarm needs the owner more than 2.5 *h* away (or hidden for 4 s) **and** a further 10 s, so a short spell of mis-scaled boxes does not raise one. A systematic sensitivity study of these thresholds would need an annotated video benchmark that does not exist yet.

<p align="center">
  <img src="docs/figures/figA1_ownership_situations.png" width="900" alt="Situations that challenge the ownership rules" />
  <br/><sub><b>Figure A1.</b> Situations that challenge the ownership rules; distances in person-heights <i>h</i>, every piece of luggage in view is detected. Camera geometry and resolution: (a) on the oblique AVSS 2007 camera 1 <i>h</i> is 241 px near the camera and 111 px at the far end, and the trolley next to the owner is 88 × 156 px; (b) the high ABODA video10 camera looks down on a bag put on a table, above the floor point from which distances are measured; (c) at the far end of the AVSS 2007 hard clip a trolley is only 26 × 48 px and is detected at confidence 0.16; (d) a dark 46 × 64 px bag on the light floor of ABODA video1. Person height, companions and crowds: (e) with the head outside the frame the box is shorter than the person; (f) the same owner measures 143 px while his trolley hides his legs and 241 px a few seconds later; (g) the carrier (0.51 <i>h</i> from the bag) and a companion beside him (0.81 <i>h</i>) are both inside the 1.5 <i>h</i> ownership radius; (h) on a crowded platform two passers-by come within 0.41 <i>h</i> and 0.62 <i>h</i> of a carried case. Yellow: owner or carrier; blue: other persons; green: luggage; orange: person height.</sub>
</p>

### 6.4 Evaluation on AVSS 2007 and ABODA

**Fourteen clips** — all three i-LIDS AVSS 2007 clips (*easy*, *medium* and *hard*, on a metro platform) and **all eleven ABODA videos**, which cover crowded platforms, indoor and outdoor scenes, night-time footage, abrupt lighting changes, classrooms and a crowded station hall, and include two clips without any abandonment. Parameters were set by inspecting failures on the crowded medium clip (**development sequence**); all other clips are **held out** and were run unchanged. Each clip was processed with four luggage detectors — YOLOv12s and YOLO26s, official and custom — with persons from the official model of the same family.

**How outcomes are judged.** The clips carry **no frame-level annotations**. For every clip the abandonment (if any), the abandoned object, its owner and the instant the owner leaves were determined by **inspecting the original video, independently of any detector output**. An alarm counts as correct when it is raised on the abandoned object, the owner is correct when the elected person is the one seen bringing the bag, and an alarm on any other object is a false alarm. With so few events and no frame-level ground truth, the results are an event-level check of how detection quality propagates to alarms, not a benchmark.

**Outcome per clip** (paper Table 10). ✓ = alarm on the abandoned bag naming the person who brought it; a bare time = right bag, wrong owner; *no alarm* = event missed (in every such case the detector never found the standing bag); on the two clips without abandonment ✓ means no alarm was raised.

| Clip | Condition | YOLOv12s official | **YOLOv12s custom** | YOLO26s official | YOLO26s custom |
|---|---|:---:|:---:|:---:|:---:|
| AVSS medium (dev.) | indoor, crowded platform | ✓ 31.9 s | ✓ **31.4 s** | 35.4 s, wrong owner | 36.5 s, wrong owner |
| AVSS easy | indoor platform | ✓ 29.9 s | ✓ 29.9 s | ✓ 29.9 s | ✓ 29.9 s |
| AVSS hard | crowded platform, distant trolley | no alarm ᵃ | ✓ **44.6 s** | no alarm ᵃ | no alarm ᵃ |
| ABODA video1 | indoor corridor, two people | 29.8 s, wrong owner | ✓ **30.1 s** | 32.0 s, wrong owner | ✓ 29.8 s |
| ABODA video2 | outdoor street | ✓ 24.1 s | ✓ 23.9 s | ✓ 24.3 s | ✓ 24.0 s |
| ABODA video3 | outdoor sidewalk | ✓ 21.3 s | ✓ 21.2 s | no alarm ᵃ | ✓ 21.4 s |
| ABODA video4 | outdoor, small far bag | no alarm ᵃ | ✓ **19.6 s** | no alarm ᵃ | no alarm ᵃ |
| ABODA video5 | night | no alarm ᵇ | no alarm ᵇ | no alarm ᵇ | no alarm ᵇ |
| ABODA video6 | lighting change | ✓ 38.7 s | ✓ 38.5 s | ✓ 39.0 s | ✓ 38.8 s + false alarm ᶜ |
| ABODA video7 | companion walks with owner | 27.4 s, wrong owner ᵈ | 27.2 s, wrong owner ᵈ | 27.9 s, wrong owner ᵈ | 27.6 s, wrong owner ᵈ |
| ABODA video8 | no abandonment; owner behind a pillar | ✓ | false alarm ᵉ | ✓ | ✓ |
| ABODA video9 | classroom, bag on a table | ✓ 54.5 s | ✓ 54.5 s | no alarm | no alarm |
| ABODA video10 | classroom | ✓ 32.9 s | ✓ 32.9 s | ✓ 32.6 s | ✓ 32.6 s |
| ABODA video11 | no abandonment; crowded station hall | false alarm ᶠ | ✓ | false alarm ᶠ | ✓ |
| **Alarms on the bag** | | 9/12 | **11/12** | 7/12 | 8/12 |
| **Owner also correct** | | 7/9 | **10/11** | 4/7 | 6/8 |
| **False alarms** | | 1 | 1 | 1 | 1 |
| **Silent without abandonment** | | 1/2 | 1/2 | 1/2 | 2/2 |

<sub>ᵃ small or distant bag never detected while unattended · ᵇ bag not detected at night · ᶜ alarm on a shadow after the light switch · ᵈ the companion walking beside the owner is elected · ᵉ the owner sits hidden behind a pillar for more than 4 s · ᶠ alarm on luggage of a waiting passenger.</sub>

**Event-level rates** (paper Appendix A.8, Table A7; 12 abandonment events, 2 clips without). An alarm is a true positive when it is raised on the abandoned object within [−5, +15] s of the reference alarm time of the rule (departure instant plus dwell time); any other alarm is a false positive, an abandonment without such an alarm a false negative. *Owner* is the share of true positives with the correct owner; *time error* the mean absolute difference from the reference alarm time over true positives. For the PETS rule only the distance and dwell thresholds change (3 m = 1.76 *h*, 30 s).

| Rule | Luggage detector | TP | FP | FN | P | R | Owner | Time error (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (2.5 *h*, 10 s) | YOLOv12s official | 9 | 1 | 3 | 0.90 | 0.75 | 0.78 | 1.9 |
| | **YOLOv12s custom** | **11** | 1 | **1** | **0.92** | **0.92** | **0.91** | **1.5** |
| | YOLO26s official | 7 | 1 | 5 | 0.88 | 0.58 | 0.57 | 2.3 |
| | YOLO26s custom | 8 | 1 | 4 | 0.89 | 0.67 | 0.75 | 2.0 |
| PETS 2006 (3 m, 30 s) | YOLOv12s official | 8 | 0 | 4 | 1.00 | 0.67 | 0.75 | 2.6 |
| | **YOLOv12s custom** | **11** | 1 | **1** | 0.92 | **0.92** | **0.91** | **1.9** |
| | YOLO26s official | 6 | 0 | 6 | 1.00 | 0.50 | 0.50 | 3.1 |
| | YOLO26s custom | 7 | 0 | 5 | 1.00 | 0.58 | 0.71 | 2.7 |

With the custom YOLOv12s the pipeline detects **11 of the 12 abandonments** (10 of 11 on the 13 held-out clips) with one false alarm, and names the correct owner in all but one detected event; for this detector the two rules give the same outcome. With the longer dwell of the PETS rule the other three detectors lose their false alarm but miss one further event each, where the luggage is occluded or removed before 30 s. The ranking of the detectors follows their detection quality: those that find small, standing luggage more reliably miss fewer events, those that track the carried bag more reliably elect the right owner more often. The numbers are small and carry wide uncertainty.

**Why runs fail.** Most missed events are small or distant standing bags (AVSS hard, ABODA video3, video4 and video9) and the night-time clip (video5), where the detector never finds the standing luggage. The association logic causes the wrong owners of ABODA video7 for all four detectors and of video1 for the two official detectors, when a companion walks beside the owner; the wrong owners of the YOLO26s detectors on AVSS medium follow from the late detection of the trolley. The false alarms have three causes: a shadow after the light switch (video6), luggage of a waiting passenger in the crowded hall (video11) and, for the custom YOLOv12s, an owner sitting hidden behind a pillar for more than 4 s (video8). On the AVSS hard clip the distant trolley is found while it stands unattended only by the custom YOLOv12s (in 52% of those frames), which raises the only alarm on that clip.

**Share of frames (%) in which each detector found the abandoned bag while carried / the bag while unattended / its owner** (paper Table 11; owners come from the person model, shared by the official and custom member of a family; reference positions from the YOLOv12s custom run; – = no unattended phase):

| Clip | YOLOv12s official | **YOLOv12s custom** | YOLO26s official | YOLO26s custom |
|---|:---:|:---:|:---:|:---:|
| AVSS medium | 58 / 81 / 100 | **79 / 94 / 100** | 54 / 60 / 72 | 52 / 56 / 72 |
| AVSS easy | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| AVSS hard | 31 / 0 / 88 | **47 / 52 / 88** | 22 / 0 / 70 | 26 / 0 / 70 |
| ABODA video1 | 71 / 100 / 100 | **95 / 99 / 100** | 48 / 100 / 99 | 66 / 100 / 99 |
| ABODA video2 | 76 / 92 / 99 | 88 / 96 / 99 | 61 / 83 / 97 | 70 / 88 / 97 |
| ABODA video3 | 69 / 71 / 100 | 84 / 87 / 100 | 41 / 0 / 98 | 57 / 64 / 98 |
| ABODA video4 | 52 / 0 / 100 | **73 / 58 / 100** | 33 / 0 / 99 | 45 / 0 / 99 |
| ABODA video5 | 21 / 0 / 81 | 34 / 0 / 81 | 12 / 0 / 74 | 18 / 0 / 74 |
| ABODA video6 | 64 / 77 / 92 | 80 / 85 / 92 | 55 / 72 / 88 | 63 / 79 / 88 |
| ABODA video7 | 58 / 95 / 97 | 72 / 97 / 97 | 44 / 90 / 95 | 53 / 93 / 95 |
| ABODA video8 | 67 / – / 89 | 81 / – / 89 | 59 / – / 86 | 66 / – / 86 |
| ABODA video9 | 74 / 100 / 100 | **91 / 100 / 100** | 35 / 0 / 97 | 38 / 0 / 97 |
| ABODA video10 | 81 / 100 / 100 | 88 / 100 / 100 | 82 / 100 / 96 | 83 / 100 / 96 |
| ABODA video11 | 49 / – / 83 | 63 / – / 83 | 38 / – / 79 | 46 / – / 79 |
| **Five figure clips** | 77 / 95 / 100 | **91 / 98 / 100** | 62 / 64 / 93 | 66 / 63 / 93 |
| **All 14 clips** | 66 / 78 / 95 | **80 / 86 / 94** | 51 / 59 / 89 | 59 / 65 / 89 |

<sub>The five figure clips (AVSS medium and easy, ABODA video1, video9, video10; Figures 10–15) pool 3,108 carried, 4,475 unattended and 2,349 owner frames.</sub>

<p align="center">
  <img src="docs/figures/fig16_abandoned_bag_detection_share.png" width="860" alt="Share of frames with the abandoned bag detected" />
  <br/><sub><b>Figure 16.</b> Share of frames in which each detector found the abandoned bag, (a) while carried by its owner and (b) while it stands unattended (✗ = no alarm). Panel (b) decides whether the alarm fires at all; panel (a) decides whether the owner named with it is the right person.</sub>
</p>

On these five clips no run raised a false alarm and every alarm that fired was on the abandoned object — on so few clips an anecdote, not a rate; over all 14 clips the table above records isolated false alarms and missed events, each with its cause. With the custom YOLOv12s the pipeline detects **all five abandonments and names the right owner in each**; on the held-out clips the alarm fires 10 s after the owner was watched leaving (AVSS) or 14 s after he left the field of view (ABODA: 4 s grace + 10 s dwell). Three conclusions follow:

1. **Whether the alarm fires is decided by detecting the standing bag.** Every run that found it in more than half of the unattended frames raised the alarm. Both YOLO26s detectors never find the bag on the table in ABODA video9 and miss the event entirely.
2. **Whether the right owner is named is decided by detecting the bag while it is carried.** The official YOLOv12s and both YOLO26s detectors find the carried bag in 62–77% of frames against **91%** for the custom YOLOv12s, which thins the carrying evidence: in video1 two of them elected the companion walking beside the owner.
3. **On these clips the tracking and ownership logic is not the limiting factor — small-luggage detection is.** The same logic that is correct on every clip with the custom YOLOv12s degrades only where the detector loses the bag. This is the practical form of the headline result: the small-object gains are what an event-level system actually consumes.

Each rule of the pipeline was added because the previous one exposed the next error. With all of them, the development-clip alarm fires at **31.4 s on the correct owner**, against 35.2 s on a drifting identity for a color-histogram re-ID baseline (the same pipeline with OSNet replaced by the color histogram of §6.1).

**Our tracker vs ByteTrack and SORT.** No prior system was run on the same clips, so the comparison above is between detectors within one pipeline. To compare the identity-keeping stage with standard trackers, the complete pipeline was also run with **ByteTrack** and with **SORT** in its place (`--tracker bytetrack` / `--tracker sort`), keeping the detector, the ownership rules and the alarm logic unchanged, on the 14 clips. Our tracker creates about **three times fewer** person and luggage identities than either standard tracker, and the gap grows with the density of the scene, because the standard trackers start a new number after most occlusions whereas the pipeline recovers the identity. On the simple clips the three trackers raise the same alarms at practically the same time, so there the outcome is decided by the detector; the alarms differ only on the crowded clips. BoT-SORT was not run separately: it adds camera-motion compensation, which fixed cameras do not need, and an appearance model, which the pipeline already has through OSNet.

### 6.5 Clip gallery

Every figure shows the same frames processed by all four runs — top: YOLOv12s official | YOLOv12s custom; bottom: YOLO26s official | YOLO26s custom. All paper figures, with their full captions, are collected in [`docs/figures`](docs/figures).

<details open>
<summary><b>AVSS 2007 easy — all four runs agree</b></summary>
<p align="center"><img src="docs/figures/fig10_avss2007_easy.png" width="760" alt="AVSS 2007 easy clip" /></p>

(a) 17.0 s: the owner walks with the trolley and all four runs pair it with him. (b) 32.6 s, 13 s after he left: the same alarm, the same owner and practically the same clock in all four runs.
</details>

<details>
<summary><b>AVSS 2007 medium — the crowded development clip</b></summary>
<p align="center"><img src="docs/figures/fig11_avss2007_medium.png" width="760" alt="AVSS 2007 medium clip" /></p>

(a) 23.6 s: the owner (P15) has walked away from the trolley. Both YOLOv12s runs have started the clock; both YOLO26s runs have given the trolley to a passenger (P9) who is out of view, so no clock runs at all. (b) 36.9 s: all four runs are in alarm on the trolley, but the YOLO26s runs name the passenger, and their clocks lag (12 s and 10 s against 16 s and 15 s) because the clock starts when that run's elected owner is seen leaving.
</details>

<details>
<summary><b>ABODA video1 — who carries the bag decides the owner</b></summary>
<p align="center"><img src="docs/figures/fig12_aboda_video1.png" width="680" alt="ABODA video1" /></p>

(a) 11.6 s: two men enter together and one carries the bag. YOLOv12s official finds it at 0.44 and as a trolley; the two official runs elect the companion (P2), the two custom runs the man actually carrying the bag (P1). (b) 33.1 s: all four raise the alarm on the right bag, two of them naming the companion.
</details>

<details>
<summary><b>ABODA video9 — the only missed event among the five figure clips</b></summary>
<p align="center"><img src="docs/figures/fig13_aboda_video9.png" width="680" alt="ABODA video9" /></p>

(a) 33.7 s: all four runs detect the bag while its owner carries it to the table. (b) 54.7 s: both YOLOv12s runs raise the alarm; neither YOLO26s run detects the bag once it stands still on the table ("no luggage in view"), so no alarm is possible. This is the only missed event among the five figure clips, and a detection failure, not a logic failure.
</details>

<details>
<summary><b>ABODA video10 — a spurious detection that does not matter</b></summary>
<p align="center"><img src="docs/figures/fig14_aboda_video10.png" width="680" alt="ABODA video10" /></p>

(a) 13.1 s: all four runs detect the backpack and its owner; YOLO26s official adds a spurious second backpack (bck3, detected with confidence 0.16) and scores the owner at 0.48 against 0.78 for YOLOv12s. (b) 33.4 s: the same alarm, owner and clock in all four runs.
</details>

<details>
<summary><b>AVSS 2007 medium at 2.9 s — the crowd</b></summary>
<p align="center"><img src="docs/figures/fig15_avss2007_medium_crowd.png" width="760" alt="AVSS crowd" /></p>

The YOLOv12s detectors find 7 and 6 bags, the YOLO26s detectors 5 each, and the YOLO26s person model scores the same people lower (e.g. 0.30 against 0.70) — the mechanism behind its 72% owner-detection rate on this clip.
</details>

---

## 🔑 7. Key findings

1. **Small-object gains are real and measurable** — +3.44% (YOLO26s) and +2.85% (YOLOv12s) small-object mAP@50, at 9.5 and 11.0 standard errors above the measured noise.
2. **The two axes behave differently** — the architecture improves both detection and localization and carries most of the gain (mainly the stride-4 level, strengthened by content-aware upsampling); the loss change helps YOLO26s on its own but YOLOv12s only on top of the stride-4 level. The combination is best on YOLOv12s and tied with the architecture alone on YOLO26s.
3. **Mechanisms do not transfer between detectors** — none of the four cross-detector transfers gives a resolved gain on the primary metric, and the two central explanations hold under direct tests. The problem diagnosis was right (small objects *are* under-weighted, IoU *is* noisier at small scales, the coarsest level *does* receive few positives); the mechanism was wrong about the *detector*, because each intervention depends on a detail the configuration surface hides — the presence of a DFL, the presence of NMS, the topology of the branch it deepens.
4. **Custom YOLO26s is the best accuracy–speed trade-off** — the same small-object accuracy as custom YOLOv12s at ~2.5× the frame rate, with 27.7% fewer parameters, and at 640 px it matches a 960-px baseline at about half the computation. For YOLOv12s, a larger input is the stronger simple alternative.
5. **Detection is the bottleneck of event-level systems** — across the four detectors, most missed events on the 14 clips trace back to missed luggage detections rather than to the association logic; the small-object gains are exactly what the pipeline consumes.
6. **Leakage control and seeded evaluation change the picture** — without them, neither the gains nor the transfer failures could be told apart from noise and memorization.

---

## 🚧 8. Limitations

- Seeded intervals cover the four configurations per detector; the wider exploratory sweep is single-run and is reported as a search, not as evidence.
- The batch-size confound on the architectural axis is bounded (two estimates, both within single-run noise) but not eliminated.
- The DFL-range explanation for the YOLOv12s large-object loss is consistent with the data but untested.
- All detection results are on a single dataset; the trade-off between small-object precision and recall ceiling may be a property of bird's-eye luggage imagery rather than of small objects in general.
- The split removes near-duplicate frames but is **not camera-disjoint** (§2.3): the metrics measure generalization to unseen moments of the monitored scenes, not to unseen cameras.
- Inter-annotator agreement was not measured: every image was reviewed a second time by the first author and a random sample audited by the second, but there was no independent second annotation pass.
- The comparison with simpler alternatives covers higher input resolution, tiled inference, larger models and two other detector families, but not published small-object losses and heads (NWD-type losses, existing P2-head YOLO variants, SAO-YOLO), whose code or settings could not be reproduced under our protocol.
- The event-level evaluation, although extended to 14 clips, is judged by inspection of the original videos rather than against frame-level ground truth and remains small: its rates carry wide uncertainty, the pipeline parameters were tuned on a single crowded clip, and night-time and abrupt lighting changes are represented by few clips. The detection shares use reference positions from the YOLOv12s custom run, which favours that detector. A larger video benchmark annotated at frame level is needed to turn these outcomes into rates with error bars.

---

## 🧳 9. Released models

Six checkpoints are published as assets of the [**GitHub Release**](../../releases/latest) (the files are too large for git). Their test-split results are reported in the paper (§5).

| Checkpoint | Detector | Architecture | Loss / assignment | Config | Env |
|---|---|---|---|---|:---:|
| `yolov12s_default.pt` | YOLOv12s | stock | stock | — (official `yolov12s.pt`) | A |
| `yolov12s_lsshift_sqrt.pt` | YOLOv12s | **ls_shift** — P2 + DySample, global context at P2, snake conv k = 9 at P3–P5 | **curriculum area weighting** (α 0.7 → 0.3, A^-1/2, p_small 32, ρ 2.0) | [`yolov12s-lsshift.yaml`](configs/yolov12/yolov12s-lsshift.yaml) | A |
| `yolov12x_lsshift.pt` | YOLOv12x | ls_shift (x scale) | stock ¹ | [`yolov12x-lsshift.yaml`](configs/yolov12/yolov12x-lsshift.yaml) | A |
| `yolo26s_default.pt` | YOLO26s | stock | stock | — (official `yolo26s.pt`) | B |
| `yolo26s_p234rich_beta1.pt` | YOLO26s | **p2dys-p234rich** — P2 inserted + DySample, stride-32 head removed, depth 4 at P2/P3 | **task alignment β = 1** | [`yolo26-p2dys-p234rich.yaml`](configs/yolo26/yolo26-p2dys-p234rich.yaml) | B |
| `yolo26x_p234rich.pt` | YOLO26x | p2dys-p234rich (x scale) | stock | [`yolo26x-p2dys-p234rich.yaml`](configs/yolo26/yolo26x-p2dys-p234rich.yaml) | B |

All six: 70 epochs, 640 px, seed 0, `deterministic=True`, `close_mosaic=10`, initialized from the official COCO checkpoints. Classes: `backpack`, `bag`, `trolley`.

**Notes**

- ¹ The YOLOv12x run was launched with the curriculum-weighting settings (they appear in [`results/train_args/yolov12x_lsshift.yaml`](results/train_args/yolov12x_lsshift.yaml)), but the loss module installed at the time did not implement them, so the published YOLOv12x model was trained with the stock loss. `train/train_yolov12.py` reproduces it that way.
- The YOLOv12 checkpoints are **final-epoch** weights: the training code used for those runs wrote the epoch-70 checkpoint to `best.pt`. When retraining with this repository, evaluate `weights/last.pt` to match. The YOLO26 checkpoints are the standard `best.pt`.
- The checkpoints contain the custom modules, so load each one in its patched environment (**A** for YOLOv12, **B** for YOLO26 — see [§11](#-11-installation)).

---

## 📁 10. Repository structure

```
NewLuggageDataset/
├── configs/
│   ├── yolov12/
│   │   ├── yolov12s-lsshift.yaml          final YOLOv12s graph (paper)
│   │   ├── yolov12x-lsshift.yaml          same graph, x scale
│   │   └── yolov12s_architectures.yaml    final + baseline + 9 tried graphs, each with what / why / outcome
│   └── yolo26/
│       ├── yolo26-p2dys-p234rich.yaml     final YOLO26s graph (paper)
│       ├── yolo26x-p2dys-p234rich.yaml    same graph, x scale
│       └── yolo26s_architectures.yaml     final + baseline + 9 tried graphs, each with what / why / outcome
├── ultralytics_patches/
│   ├── setup_env.sh                       clones the base commit, copies the patched files, pip-installs
│   ├── v12/ultralytics/...                files changed w.r.t. sunsmarterjie/yolov12 @ 2db2bae
│   └── v26/ultralytics/...                files changed w.r.t. ultralytics/ultralytics @ 12d61b8 (8.4.117)
├── train/
│   ├── train_yolov12.py                   reproduces the three released YOLOv12 models
│   ├── train_yolo26.py                    reproduces the three released YOLO26 models
│   ├── sweep_arch_yolov12.py              architecture sweep, 11 graphs
│   ├── sweep_arch_yolo26.py               architecture sweep, 11 graphs
│   ├── sweep_loss_yolov12.py              loss grid of Table 6, 2,941 runs
│   ├── sweep_loss_yolo26.py               assigner grid of Table 6, 480 runs
│   └── select_hyperparams.py              ranks the candidates of a sweep on the VALIDATION split (Table 6, App. A.4)
├── data/luggage_v6i.yaml                  dataset config template
├── dataset_tools/
│   ├── dataset_duplicate_audit.py         near-duplicate / leakage audit of any split (dHash, Hamming ≤ 5)
│   └── make_leakagefree_split.py          the leakage-free 75/15/10 split procedure of §2.3
├── results/
│   ├── training_curves/                   per-epoch results.csv of each released run
│   └── train_args/                        the args.yaml recorded by each released run
├── pipeline/
│   ├── unattended_luggage.py              detection + tracking + ownership + alarms (Section 6)
│   ├── simple_trackers.py                 SORT and ByteTrack, for the tracker comparison (--tracker)
│   ├── person_reid.py                     OSNet person re-identification
│   ├── reid_thresholds.json               re-ID thresholds calibrated on the development clip
│   └── make_grid_videos.py                2 × 2 comparison videos of the four detectors
├── docs/figures/                          all paper figures (1–16, A1, A2), with captions
├── original_scripts/                      the original experiment scripts, unchanged, incl. the COCO evaluator
└── weights/copy_weights.sh                collects and checksums the released checkpoints
```

**What the patches add**

| | YOLOv12 (Environment A) | YOLO26 (Environment B) |
|---|---|---|
| Modules | `DySample`, `ZGGlobalContext2`, `ZGDSConv` (`nn/modules`, `nn/tasks.py`) | `DySample`, `ZGGlobalContext2`, `ZGDSConv` |
| Loss / assignment | curriculum area weighting — α schedule, area exponent (`inv`, `pow075`, `sqrt`), small-object boost — in `utils/loss.py` | configurable task-aligned assigner (`tal_alpha`, `tal_beta`, β split, size-conditional β) in `utils/tal.py`, `utils/loss.py`; extra IoU variants in `utils/metrics.py` |
| Settings | new keys in `cfg/default.yaml` | new keys in `cfg/default.yaml`; with all of them at their defaults the loss is identical to stock Ultralytics |

---

## 🔧 11. Installation

The YOLOv12 and YOLO26 models need **different patched code bases**. Both install a package called `ultralytics`, so use one virtual environment for each.

```bash
git clone https://github.com/CostiCatargiu/NewLuggageDataset.git && cd NewLuggageDataset

# Environment A — YOLOv12 (YOLOv12 fork of Ultralytics 8.3.63)
python -m venv .venv-v12 && source .venv-v12/bin/activate
bash ultralytics_patches/setup_env.sh v12
deactivate

# Environment B — YOLO26 (Ultralytics 8.4.117, commit 12d61b8)
python -m venv .venv-v26 && source .venv-v26/bin/activate
bash ultralytics_patches/setup_env.sh v26
```

`setup_env.sh` clones the exact base commit into `third_party/`, overwrites the changed files with the versions in `ultralytics_patches/`, and installs the result in editable mode. Requirements: Python 3.10+, PyTorch 2.x with CUDA.

**Weights.** Download the six `.pt` files from the [Release](../../releases/latest) into `weights/`.

---

## 🚀 12. Usage

### 12.1 Dataset

```python
# pip install roboflow
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("guns-detection-cvwjs").project("luggagedataset-24pgo")
dataset = project.version(6).download("yolov8")   # YOLO format: train / valid / test
```

Then set `path:` in [`data/luggage_v6i.yaml`](data/luggage_v6i.yaml) to `dataset.location`. The split is already leakage-free; use it as is — and verify it yourself:

```bash
python dataset_tools/dataset_duplicate_audit.py --data data/luggage_v6i.yaml
# -> VERDICT: no cross-split near-duplicates at this threshold — splits look clean.
```

The audit also writes `duplicate_audit_report.json` (within-split redundancy, cross-split counts) and, if any leakage is found, `leakage_pairs.csv` with every offending pair. To apply the same procedure to new or extended data, edit the three paths at the top of [`dataset_tools/make_leakagefree_split.py`](dataset_tools/make_leakagefree_split.py) and run it; it writes a ready-to-train dataset with its own `data.yaml` and a `resplit_report.json` (clusters, split sizes, clusters spanning splits — must be 0).

### 12.2 Reproduce the released models

```bash
# Environment A
python train/train_yolov12.py --data data/luggage_v6i.yaml --model yolov12s_default
python train/train_yolov12.py --data data/luggage_v6i.yaml --model yolov12s_lsshift_sqrt
python train/train_yolov12.py --data data/luggage_v6i.yaml --model yolov12x_lsshift

# Environment B
python train/train_yolo26.py --data data/luggage_v6i.yaml --model yolo26s_default
python train/train_yolo26.py --data data/luggage_v6i.yaml --model yolo26s_p234rich_beta1
python train/train_yolo26.py --data data/luggage_v6i.yaml --model yolo26x_p234rich
```

Settings are exactly those of the released runs, including the batch sizes (54 / 28 / 8 for YOLOv12 s / s-custom / x and 82 / 48 / 12 for YOLO26). These were chosen for a single 24 GB GPU; changing `--batch` changes the results. The recorded `args.yaml` of every released run is in [`results/train_args/`](results/train_args).

### 12.3 Sweeps

Four scripts show how the searches behind §3.7 were run. They take **no arguments**: the configuration (dataset path, epochs, batch, …) sits at the top of each file, followed by every run it will train. Each script writes one folder per run and a `<project>_results.json` with the overall mAP@50 and mAP@50-95 of every run on the **validation** and the **test** split and the run folder, updated after each run. The final table of each script is sorted by validation mAP@50; the test columns are for reporting only.

| Script | Env | Runs | What varies |
|---|:---:|---:|---|
| [`sweep_arch_yolov12.py`](train/sweep_arch_yolov12.py) | A | 11 | the graph — final, baseline and 9 tried variants, each YAML embedded with what / why / outcome; stock loss, batch 32 |
| [`sweep_arch_yolo26.py`](train/sweep_arch_yolo26.py) | B | 11 | the graph — as above; batch 48; pretrained PAN rows remapped for graphs with an inserted P2 level |
| [`sweep_loss_yolov12.py`](train/sweep_loss_yolov12.py) | A | 2,941 | full grid α_s × α_e × area exponent × p_small × ρ = 7 × 4 × 3 × 5 × 7, plus a stock-loss reference |
| [`sweep_loss_yolo26.py`](train/sweep_loss_yolo26.py) | B | 480 | (9 β + 6 β splits + 5 size-conditional β) × 6 α × 4 top-k |

```bash
# Environment A
python train/sweep_arch_yolov12.py
python train/sweep_loss_yolov12.py
# Environment B
python train/sweep_arch_yolo26.py
python train/sweep_loss_yolo26.py
```

- The loss grids run the stock reference first, then the paper setting, then the rest. Runs already in the results file are skipped, so a stopped grid resumes where it stopped. To run a smaller grid, delete values from the lists at the top; to run single settings, list their names in `ONLY`.
- One run takes about one GPU-hour (RTX 4090, 70 epochs): plan accordingly for the full grids.
- The loss grids use the stock graph; to run one on the custom graph, set `MODEL` to the graph's YAML in `configs/` (and `BATCH` to 32 for YOLOv12, 48 for YOLO26).
- On YOLO26 the top-k is a constructor argument of the assigner rather than a training key, so the script sets it through an `on_train_start` callback.

**Selecting a setting — on validation only.** The paper ranks candidates by small-object mAP@50 on the validation split (§3.7). [`select_hyperparams.py`](train/select_hyperparams.py) does this from the results file of a sweep: it evaluates the best checkpoint of every run on the validation split with COCO-style AP (area convention, small < 32²), ranks the runs, and for every searched parameter prints the selected value, the runner-up and their gap, marking gaps below the single-run noise of 0.61 points as ties. `--also-test` adds the test score of each candidate next to it, for reporting only (the comparison of Appendix A.4).

```bash
python train/select_hyperparams.py runs_loss_yolov12_results.json            # in the environment of the runs
python train/select_hyperparams.py runs_loss_yolo26_results.json --also-test --out selection_yolo26.json
```

Scores are cached in each run folder (`coco_val.json`), so a second call is instant. `--around <run>` sets the centre of the per-parameter slices (for one-factor-at-a-time searches, the reference setting).

### 12.4 Evaluation

Quick check with the Ultralytics evaluator (overall mAP@50 / mAP@50-95):

```bash
yolo val model=weights/yolo26s_p234rich_beta1.pt data=data/luggage_v6i.yaml split=test imgsz=640   # Environment B
yolo val model=weights/yolov12s_lsshift_sqrt.pt  data=data/luggage_v6i.yaml split=test imgsz=640   # Environment A
```

The paper's metrics — including mAP@50 by object size, precision, recall and F1 — come from the COCO evaluator in [`original_scripts/CocoEvalAllFolders_luggage.py`](original_scripts/CocoEvalAllFolders_luggage.py). Paths and the size bins are set at the top of the script: for the COCO area convention of the paper set `SMALL_THRESH = 32` and `LARGE_THRESH = 96`. [`train/select_hyperparams.py`](train/select_hyperparams.py) computes the same per-size AP for a single checkpoint (`coco_val.json` / `coco_test.json` in the run folder).

### 12.5 Inference

```python
from ultralytics import YOLO   # inside Environment B

model = YOLO("weights/yolo26s_p234rich_beta1.pt")
results = model.predict("path/to/frame_or_video.mp4", imgsz=640, conf=0.25, save=True)
```

The custom YOLO26s is the recommended detector for deployment: the same small-object accuracy as the custom YOLOv12s at about 2.5× the frame rate (§5.6).

### 12.6 Unattended-luggage pipeline

The full event-level system of Section 6 — luggage + person detection, tracking, OSNet re-identification, ownership and alarms — is in [`pipeline/`](pipeline) ([details](pipeline/README.md)). Put the clips in `videos/` (ABODA `video1.avi` … `video11.avi` from [github.com/kevinlin311tw/ABODA](https://github.com/kevinlin311tw/ABODA); the AVSS 2007 clips `AVSS07_medium.mpg`, `AVSS07_easy.mpg` and `AVSS07_hard.mpg` are distributed separately), then from the repository root:

```bash
pip install scipy opencv-python gdown          # gdown fetches the OSNet weights once

# Environment A
python pipeline/unattended_luggage.py --model yolov12-custom videos/video1.avi
python pipeline/unattended_luggage.py --all --models yolov12-official,yolov12-custom          # the 14 clips (Table 10)
python pipeline/unattended_luggage.py --all --five --models yolov12-official,yolov12-custom   # the 5 figure clips
python pipeline/unattended_luggage.py --all --models yolov12-custom --rule pets               # PETS 2006 rule, 3 m / 30 s
python pipeline/unattended_luggage.py --all --models yolov12-custom --tracker bytetrack       # tracker comparison
# Environment B
python pipeline/unattended_luggage.py --all --models yolo26-official,yolo26-custom

python pipeline/make_grid_videos.py            # 2 x 2 comparison videos (Figures 10-15 layout)
```

Each run writes the annotated video next to its input, and `events.json` plus a per-frame decision log (`trace.jsonl`) to `runs_pipeline/`; `--all` adds a summary table and CSV of alarms, alarm times, owners and identity counts (the identity counts are what the tracker comparison compares). The alarms are not scored automatically: there is no frame-level ground truth, so compare them with the events you note while watching the original clip.

### 12.7 Sanity checks

<details>
<summary><b>✅ Did it work?</b> — click to expand</summary>

<br>

- **Right environment** — `python -c "from ultralytics.nn.modules import DySample, ZGGlobalContext2, ZGDSConv"` runs without error in both environments; a YOLOv12 checkpoint only loads in Environment A, a YOLO26 checkpoint only in Environment B.
- **Right dataset version** — the test split has **1,219 images and 6,172 boxes** (Roboflow version 6), and `dataset_tools/dataset_duplicate_audit.py` reports 0 cross-split near-duplicates.
- **Pretrained weights transferred** — the sweep scripts print `[init] … of parameters from yolo…s.pt`; for the final graphs this is above 80%, and the stock graphs show 100%.
- **Loss settings live** — the `args.yaml` of a run lists the loss keys you set; compare with [`results/train_args/`](results/train_args).
- **Ballpark** — a single seed of the combined model should land within about one point of the paper's 3-seed means (small-object mAP@50 79.91 for YOLO26s, 79.87 for YOLOv12s); the seed-to-seed spread is up to ±0.42.
- **Per-size numbers** — use the COCO evaluator ([§12.4](#124-evaluation)); `model.val()` alone does not give the size bins.

</details>

---

## ❓ 13. FAQ

<details>
<summary><b>Which checkpoint should I use?</b></summary>
<br>
For a detector alone, the <b>custom YOLO26s</b> (<code>yolo26s_p234rich_beta1.pt</code>): the same small-object accuracy as the custom YOLOv12s at about 2.5× the frame rate and 27.7% fewer parameters. Inside the unattended-luggage pipeline, the <b>custom YOLOv12s</b> (<code>yolov12s_lsshift_sqrt.pt</code>) did better in the pipeline: on the 14 clips it detected 11 of the 12 abandonments, and on the five figure clips it found the carried bag in 91% of frames, which is what lets the pipeline name the right owner.
</details>

<details>
<summary><b>Why is the stride-4 level appended on YOLOv12s but inserted on YOLO26s — and why is stride 32 removed only on YOLO26s?</b></summary>
<br>
On YOLO26s the stride-32 level draws 0.01 positives per small object, so its head is nearly idle; removing it and moving the capacity to strides 4 and 8 makes the model smaller and adds a further step on top of the stride-4 level and DySample, which carry most of the gain (component ablation, paper Appendix A.5). On YOLOv12s the same change costs 6.1% of large-object mAP@50: a YOLOv12s anchor expresses each box edge as a 16-bin distribution in feature cells, so a stride-16 anchor reaches at most 256 px and stride 32 is needed for large boxes. YOLO26s regresses offsets directly and has no such range limit (§5.5).
</details>

<details>
<summary><b>Why does β = 1 help YOLO26s but not YOLOv12s?</b></summary>
<br>
YOLO26s has no NMS: its one-to-one branch picks exactly one anchor per object by argmax, and that branch's weight rises from 0.2 to 0.9 during training, so the assigner's ranking decides the final box. On YOLOv12s a small object holds ~7.7 positives and NMS pools their predictions, which absorbs a noisy ranking (§3.4, §5.5).
</details>

<details>
<summary><b>The loss change alone lowers mAP@50-95. Is that a bug?</b></summary>
<br>
No, and it is not a real trade-off either: the change of the loss axis on its own (−0.19 points on YOLO26s, −0.20 on YOLOv12s) is below the noise floor (§5.1). On YOLOv12s the curriculum loss alone is a null result on the primary metric too; it pays off only on top of the stride-4 level (+1.08 points). On YOLO26s the architecture alone and the combination are tied on small objects (§3.4, §5.1).
</details>

<details>
<summary><b>Why are there no "best run" numbers per cell?</b></summary>
<br>
Because they would tabulate selection bias. Re-running configurations that had won an exploratory round regressed by −0.55 points on average; picking the best of 174 YOLO26s runs on large-object mAP@50 is expected to exceed the mean by ~7.25% from noise alone. Every reported number is a 3-seed mean of one configuration (§4, §5.3).
</details>

<details>
<summary><b>Were the hyperparameters chosen on the test split?</b></summary>
<br>
No. Every candidate is ranked by small-object mAP@50 on the <b>validation</b> split, and <code>train/select_hyperparams.py</code> reproduces that ranking from the run folders of a sweep. The paper compares the two splits (Appendix A.4): the value selected on validation is also the best on test, or within single-run noise of it, in every search (§3.7).
</details>

<details>
<summary><b>Do the AVSS 2007 / ABODA clips have ground truth?</b></summary>
<br>
Not at frame level. The abandonment, the object, the owner and the instant the owner leaves were determined by watching the original videos, independently of any detector output, and every alarm was judged against those notes (§6.4). The per-frame detection shares use reference positions from the YOLOv12s custom run, which favours that detector. Treat the event-level numbers as a check of how detection quality reaches the alarms, not as a benchmark.
</details>

<details>
<summary><b>Why two Python environments?</b></summary>
<br>
YOLOv12 lives in a fork of Ultralytics 8.3.63; YOLO26 needs Ultralytics 8.4.117. Both install a package called <code>ultralytics</code>, and the patched modules differ, so each checkpoint must be loaded with its own code base (§11).
</details>

<details>
<summary><b>Why does YOLO26s miss the abandonment in ABODA video9?</b></summary>
<br>
Neither YOLO26s detector detects the bag once it stands still on the table, so no alarm is possible — a detection failure, not a logic failure. This is the clearest case of the paper's event-level conclusion: whether the alarm fires is decided by detecting the standing bag (§6.4).
</details>

<details>
<summary><b>How long do the sweeps take?</b></summary>
<br>
About one GPU-hour per run on an RTX 4090 at 70 epochs. The architecture sweeps are 11 runs each; the full loss grids are 2,941 (YOLOv12s) and 480 (YOLO26s) runs. The grid scripts skip finished runs, so they can be stopped and resumed; delete values from the lists at the top to run a smaller grid (§12.3).
</details>

<details>
<summary><b>Something does not reproduce. Who do I ask?</b></summary>
<br>
Open a GitHub issue, or write to Constantin Catargiu at <a href="mailto:constantin.catargiu95@gmail.com">constantin.catargiu95@gmail.com</a>.
</details>

---

## ✅ 14. Reproducibility checklist

- [x] Dataset publicly hosted (Roboflow, **version 6**) with the train / validation / test split used in the paper
- [x] Leakage-free split protocol fully specified (64-bit dHash, Hamming ≤ 5, union-find, stratified greedy 75/15/10, cross-split audit) — and shipped as code
- [x] Patched code pinned to exact upstream commits (YOLOv12 `2db2bae`, Ultralytics `12d61b8`) and installed by one script
- [x] Final architectures **and** every tried variant shipped as configs, each with what / why / outcome
- [x] All loss / assignment search intervals and optima reported (Table 6) and shipped as runnable grid scripts
- [x] Hyperparameters selected on the **validation** split, with the runner-up and its gap for every parameter — and the selection shipped as a script ([`select_hyperparams.py`](train/select_hyperparams.py))
- [x] Complete training and evaluation settings stated (optimizer, augmentation, seeds, evaluation thresholds; §4)
- [x] Exact training settings (`args.yaml`) and per-epoch curves of every released run
- [x] All six trained checkpoints released
- [x] Headline results reported as **mean ± std over 3 seeds**; noise floor and selection bias measured
- [x] Negative results documented — the four unresolved transfers (with direct tests of the two central explanations), β split, size-conditional β, depth 6, global context at every level, widening P2
- [x] COCO evaluator for the per-size metrics shipped
- [x] Inference-speed protocol stated (RTX 4090, batch 1, 640 px, FP16, median over 500 images, pre- and post-processing included)
- [x] Leakage-free split script and the near-duplicate / leakage audit in [`dataset_tools/`](dataset_tools)
- [x] Unattended-luggage pipeline code (tracking, re-identification, ownership, alarms) in [`pipeline/`](pipeline), with the calibrated re-ID thresholds, the 14 evaluation clips listed, the PETS 2006 rule (`--rule pets`) and SORT / ByteTrack for the tracker comparison (`--tracker`)
- [ ] Frame-level ground truth for the evaluation videos — not available; outcomes were judged by inspecting the original videos (§6.4)

---

## 🔒 15. Responsible use

**A detector, not a decision system.** The metrics above are measured on this dataset's test split; they do not transfer automatically to another camera, mounting height, resolution or crowd density. Re-measure on footage from the deployment site before trusting any figure here, and treat every alarm as a cue for human review.

**The pipeline tracks people.** Ownership relies on following individuals and re-identifying them with appearance embeddings (OSNet). Video surveillance and automated processing of personal data are regulated (e.g. GDPR in the EU); compliance — including any required impact assessment — is the deployer's responsibility.

**Event-level evidence is small.** The alarm results rest on 14 public clips, one of them the development sequence, judged by inspection rather than against frame-level ground truth; they show how detection quality reaches the alarms, not a deployable rate. A larger annotated video benchmark is needed before quoting alarm accuracy.

---

## 📖 16. Citation

If you use LuggageDataset v6i or this code, please cite:

```bibtex
@article{catargiu2026luggage,
  title   = {Unattended Luggage Detection Using Enhanced YOLO Models and a Custom Dataset},
  author  = {Catargiu, Constantin and Ciocoiu, Iulian B.},
  journal = {Manuscript under review},
  year    = {2026}
}
```

The leakage-free splitting procedure and the curriculum area weighting build on our earlier work:

```bibtex
@article{catargiu2026weapon,
  title   = {Real-Time Weapon Detection Using Enhanced YOLO12 Models and a Custom Dataset},
  author  = {Catargiu, Constantin and Ciocoiu, Iulian B.},
  journal = {IEEE Access},
  volume  = {14},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3721157}
}
```

---

## 📜 License

| Component | Terms |
|---|---|
| 💻 **Code** in this repository | **GNU AGPL-3.0** (see [`LICENSE`](LICENSE)) — inherited from [Ultralytics](https://github.com/ultralytics/ultralytics) and [YOLOv12](https://github.com/sunsmarterjie/yolov12), whose code is modified here |
| 🏋️ **Trained checkpoints** | Produced with the AGPL-3.0 code above, from LuggageDataset v6i |
| 📦 **LuggageDataset v6i** | **CC BY 4.0** (annotations), distributed through Roboflow — see its [dataset page](https://universe.roboflow.com/guns-detection-cvwjs/luggagedataset-24pgo/dataset/6) |
| 🎬 **AVSS 2007 / ABODA** | Used for the event-level evaluation only; subject to their own terms |

---

## 📚 Resources

| Resource | Link |
|---|---|
| 📦 LuggageDataset v6i — **version 6**, used in the paper | https://universe.roboflow.com/guns-detection-cvwjs/luggagedataset-24pgo/dataset/6 |
| 🏋️ Trained checkpoints | [GitHub Release](../../releases/latest) |
| 🖼️ All paper figures with captions | [`docs/figures/`](docs/figures) |
| 🔷 YOLOv12 (code base of Environment A) | https://github.com/sunsmarterjie/yolov12 · paper https://arxiv.org/abs/2502.12524 |
| 🔶 YOLO26 (Ultralytics) | https://docs.ultralytics.com/models/yolo26/ |
| ⬆️ DySample — *Learning to Upsample by Learning to Sample* | https://arxiv.org/abs/2308.15085 |
| 🐍 Dynamic snake convolution | https://arxiv.org/abs/2307.08388 |
| 🧍 OSNet (person re-identification) | https://arxiv.org/abs/1905.00953 |
| 🔫 Companion work — weapon detection (leakage-free split, curriculum weighting) | https://github.com/CostiCatargiu/Yolov12_WeaponDetection |

---

## 🤝 Acknowledgements

This work builds on [Ultralytics](https://github.com/ultralytics/ultralytics), [YOLOv12](https://github.com/sunsmarterjie/yolov12), DySample, dynamic snake convolution and OSNet. We thank the authors of the i-LIDS AVSS 2007 and ABODA benchmarks for making their sequences available.

## 📬 Contact

**Constantin Catargiu** — constantin.catargiu95@gmail.com · or open a GitHub issue
<br/>**Prof. Iulian B. Ciocoiu** (corresponding author) — iciocoiu@etti.tuiasi.ro
<br/>Gheorghe Asachi Technical University of Iași, Bd. Carol I no. 11A, 700506 Iași, Romania

<p align="center"><sub>🧳 LuggageDataset v6i · enhanced YOLOv12s / YOLO26s · owner-aware unattended-luggage alarms</sub></p>
