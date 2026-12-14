# Lung adenocarcinoma progression — moscot-paired spatial dataset

Spatial-transcriptomics (Visium) atlas of **lung adenocarcinoma (LUAD) progression**, packaged
as a compact index-based dataset for training/evaluating source→target cell-state
prediction models (DEVO). Each usable cell is paired to a *future* cell in a later disease
stage of the **same patient** via optimal-transport (moscot), so a model learns the
premalignant → invasive transition.

---

## 1. Biology: the LUAD progression axis

Lung adenocarcinoma develops through a well-defined histological cascade of increasing
malignancy. Cells are labelled by the histological stage of the tissue section they came from:

| code | stage | meaning | role |
|------|-------|---------|------|
| `AAH`  | Atypical Adenomatous Hyperplasia | earliest precursor lesion | source |
| `AIS`  | Adenocarcinoma In Situ | non-invasive, lepidic growth | source |
| `MIA`  | Minimally Invasive Adenocarcinoma | ≤5 mm invasion | source |
| `LUAD` | Invasive Lung Adenocarcinoma | frank invasive cancer | **endpoint / target** |

Progression axis: **AAH → AIS → MIA → LUAD** (increasing invasiveness). The prediction task is
to transform a cell from a pre-LUAD (precursor) stage into its LUAD (invasive) counterpart.

Stage cell counts (whole atlas):

| AAH | AIS | MIA | LUAD |
|----:|----:|----:|-----:|
| 115,973 | 163,018 | 52,145 | 295,956 |

A `Normal` stage present in the raw data was **dropped** (single patient, P4) and is not part
of this dataset.

---

## 2. Scale

| property | value |
|---|---|
| spots (cells) | **627,092** |
| genes | **1,500** highly-variable genes (HVGs) |
| expression `X` | log1p-normalised (range ≈ 0–7.6), `float32` |
| cell types | **19** (TACCO argmax labels) |
| patients | **25** |
| Visium sections (GSM samples) | **55** |
| spatial neighbours | k = 6 (`nbr_idx.npy`) and k = 15 (`nbr_idx15.npy`) |

**Cell types (19):** AT1, AT2, Basal, Bcell, CD4T, CD8T, Ciliated, DC, Endothelial,
Epithelial, Fibroblast, Mast, Myeloid, NK, Neutrophil, Plasma, Secretory, SmoothMuscle, Tcell.

---

## 3. Per-patient cancer progression

Each patient contributes cells from one (or more) **pre-LUAD precursor stage(s)** plus their
**LUAD** endpoint. Cells per (patient × stage):

| patient | AAH | AIS | MIA | LUAD | split | source→target transition(s) |
|---|---:|---:|---:|---:|---|---|
| P1  | 10,043 | – | – | 6,451 | **TEST** | AAH→LUAD |
| P2  | 11,780 | – | – | 10,995 | train | AAH→LUAD |
| P3  | – | 9,950 | – | 14,330 | **TEST** | AIS→LUAD |
| P4  | 24,736 | – | – | 12,978 | train | AAH→LUAD |
| P5  | – | 10,499 | – | 12,084 | train | AIS→LUAD |
| P6  | 11,229 | – | – | 11,724 | train | AAH→LUAD |
| P7  | – | – | – | 26,690 | *unpaired* | LUAD-only (no source stage) |
| P8  | – | 5,107 | – | 12,640 | train | AIS→LUAD |
| P9  | 10,978 | 11,028 | – | 12,127 | train | AAH→AIS, AAH→LUAD, AIS→LUAD |
| P10 | – | – | 12,179 | 13,441 | **TEST** | MIA→LUAD |
| P11 | 10,928 | – | – | 11,794 | train | AAH→LUAD |
| P12 | – | 12,426 | – | 14,170 | train | AIS→LUAD |
| P13 | – | – | 13,712 | 4,880 | train | MIA→LUAD |
| P14 | – | 12,335 | – | 11,488 | train | AIS→LUAD |
| P15 | – | – | 13,250 | 14,231 | train | MIA→LUAD |
| P16 | – | 13,448 | – | 7,734 | train | AIS→LUAD |
| P17 | – | 14,326 | – | 13,515 | train | AIS→LUAD |
| P18 | – | – | 13,004 | 11,971 | train | MIA→LUAD |
| P19 | – | 13,897 | – | 12,572 | train | AIS→LUAD |
| P20 | 12,304 | – | – | 13,604 | train | AAH→LUAD |
| P21 | – | 26,298 | – | 13,348 | train | AIS→LUAD |
| P22 | 7,943 | 12,885 | – | 12,228 | train | AAH→AIS, AAH→LUAD, AIS→LUAD |
| P23 | – | 20,819 | – | 10,894 | train | AIS→LUAD |
| P24 | 6,738 | – | – | 6,276 | train | AAH→LUAD |
| P25 | 9,294 | – | – | 3,791 | train | AAH→LUAD |

Notes:
- Most patients carry **one precursor stage + LUAD**; **P9** and **P22** span two precursor
  stages (AAH *and* AIS) plus LUAD.
- **P7** is LUAD-only, so it has no source stage and contributes **no pairs** (its cells still
  exist in `X` but are never used as a training/test example).

---

## 4. Train / test split (per patient, held-out)

The split is **by patient**, so held-out evaluation measures generalisation to *new patients*,
not new cells of a seen patient.

- **Held-out TEST patients (3):** one per source stage —
  **P1** (AAH→LUAD), **P3** (AIS→LUAD), **P10** (MIA→LUAD).
- **TRAIN patients (21):** P2, P4, P5, P6, P8, P9, P11, P12, P13, P14, P15, P16, P17, P18,
  P19, P20, P21, P22, P23, P24, P25.
- **Excluded from pairing:** P7 (LUAD-only).

Pair counts:

| split | pairs | transitions |
|---|---:|---|
| **train** | 179,788 | AIS→LUAD 85,107 · AAH→LUAD 54,738 · MIA→LUAD 24,000 · AAH→AIS 15,943 |
| **test** (moscot) | 24,000 | AAH→LUAD 8,000 · AIS→LUAD 8,000 · MIA→LUAD 8,000 |
| **test_rand** (control) | 31,905 | random within-patient/stage pairs |

`test_rand_*` is a **random-pairing control**: on random pairs the `Mean(stage × celltype)`
baseline is Bayes-optimal, so it isolates how much signal comes from the moscot coupling itself.

---

## 5. moscot alignment (how source→target pairs are made)

Pairs are produced **per patient** by optimal transport between a source (precursor) stage and
a target (LUAD, or the next precursor) stage:

- **Solver:** moscot `SpatioTemporalProblem` OT coupling, run **within each patient**.
- **Parameters:** `alpha = 0.5` (balance of expression vs. spatial cost), `eps = 0.01`
  (entropic regularisation).
- **Unbalanced marginals:** source/target masses set from **proliferation / apoptosis scores**
  computed on the *full* gene matrix (cells more likely to proliferate get more outgoing mass;
  apoptotic cells less), allowing growth/death rather than a strict bijection.
- **Pair extraction:** for each source cell, its target is the argmax of the coupling row
  (some LUAD cells are hit by multiple sources — dedup by unique target where a 1:1 map is
  needed downstream).

The coupling is biologically coherent (like→like cell types ~1.5–2× above chance; expression
state and local geometry preserved) — see `fig4_moscot_matching` / `fig4_moscot_evidence`.

---

## 6. File format (compact, index-based)

`format: compact-npy` — expression and spatial structure are stored **once**; train/test
examples are stored as **integer indices** into `X`, not materialised matrices.

**Shared tensors (one row per spot; symlinked from `../lung_npy`):**

| file | shape | dtype | meaning |
|---|---|---|---|
| `X.npy` | (627092, 1500) | float32 | log1p-normalised expression (1500 HVGs) |
| `xy.npy` | (627092, 2) | float32 | spatial coordinates (per section) |
| `nbr_idx.npy` | (627092, 6) | int32 | k=6 spatial nearest-neighbour spot indices |
| `nbr_idx15.npy` | (627092, 15) | int32 | k=15 spatial neighbour indices |
| `meta.parquet` | (627092, 5) | — | per-spot: `patient, sample, stage, si, celltype` |
| `meta.json` | — | — | `stages`, `celltypes`, `genes`, split lists, pairing params |

Neighbour-mean spatial condition is gathered on the fly: `nbr_mean = X[nbr_idx].mean(1)`
(→ the model's `spatial_dim = 9000` = 6 neighbours × 1500 genes; no materialised spatial tensor).

**Pair tables (one row per source→target example):**

| file (train_ / test_ / test_rand_) | shape | meaning |
|---|---|---|
| `*_i0.npy` | (N,) int32 | **source** cell index into `X` |
| `*_i1.npy` | (N,) int32 | **target** cell index into `X` (moscot-paired) |
| `*_s0.npy` | (N,) int8  | source stage code (index into `stages`) |
| `*_s1.npy` | (N,) int8  | target stage code |
| `*_ct0.npy`| (N,) int16 | source cell-type code (index into `celltypes`) |
| `*_ct1.npy`| (N,) int16 | target cell-type code |

`stages = [AAH, AIS, MIA, LUAD]`; `celltypes` = the 19 types listed above (both in `meta.json`).

---

## 7. Loading example

```python
import json, numpy as np, pandas as pd
R = 'datasets/lung_moscot_npy'
meta = json.load(open(f'{R}/meta.json'))
ORD, CTS, GENES = meta['stages'], meta['celltypes'], meta['genes']

X   = np.load(f'{R}/X.npy',  mmap_mode='r')      # (627092, 1500) expression
NB  = np.load(f'{R}/nbr_idx.npy', mmap_mode='r') # (627092, 6) spatial neighbours
M   = pd.read_parquet(f'{R}/meta.parquet')       # patient / sample / stage / si / celltype
tr  = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0','i1','s0','s1','ct0','ct1']}
te  = {k: np.load(f'{R}/test_{k}.npy')  for k in ['i0','i1','s0','s1','ct0','ct1']}

# one training example: predict target expression from source + its spatial niche
src   = np.asarray(X[tr['i0']])                  # source cell expression
tgt   = np.asarray(X[tr['i1']])                  # moscot-paired target (future) expression
niche = np.asarray(X[np.asarray(NB[tr['i0']])]).mean(1)   # neighbour-mean spatial condition
# conditioning: source stage tr['s0'] -> target stage tr['s1'], source celltype tr['ct0']
```
