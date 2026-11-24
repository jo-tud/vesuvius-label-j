# vesuvius-label-j: keep 3D ink on its own sheet

3D ink models trained on labels copied through the depth of the slab ("extruded" labels) put ink above and below the
labelled sheet. This repository changes only the training label: ink on a thin shell at the
labelled surface (±1.5 voxels), "no ink" on the rest of the slab (±7.5 voxels) for every labelled pixel, and the depth
frame of each training crop shifted at random by up to ±6 voxels. With that label the net puts its ink on the sheet
the label belongs to.

It also holds the measure used to show this: at labelled ink spots, the share of predicted ink (p ≥ 0.5) that lies
more than half a sheet spacing away from the labelled sheet along the surface normal (the "leak" L), next to a
no-depth baseline L0 (the same predicted ink spread evenly over the slab, which is what a net with no depth
information would give). L reads only the ±7.5 voxels around the labelled surface, the same slab in which the shell
label trains every voxel off the shell to 0; it does not show where the ink goes further out, on the neighbouring
wraps (the median distance to the next sheet's centre, ~12.5 voxels, lies outside this window).

![Where the predicted ink sits in depth](depth_profile.png)

*Predicted ink by depth at labelled ink spots, one held-out segment per scroll (the one with the median shell-label
score: PHerc. 0139 w040, PHerc. 1667 w028), 160 labelled spots each, scored by nets that never saw that segment.
Blue: shell label; orange: extruded label; dotted: no-depth baseline. Grey: more than half a sheet spacing from the
labelled sheet. Top: mean raw CT at the same spots.*

## Results

Every segment was scored only by nets that never saw any of its labels (leave one segment out, two seeds each). The
thresholds and the scoring were fixed before the runs.

| scroll, scan | held-out segments | shell label | extruded label | no-depth baseline |
|---|---|---|---|---|
| PHerc. 0139, 9.362 µm, 113 keV | 5 (w035, w039, w040, w041, w044) | 2.8 / 3.8 % | 21.3 / 20.9 % | 20.5–21.3 % |
| PHerc. 1667, 2.399 µm scan at 9.6 µm (level 2), 78 keV | 6 (w013, w018, w023, w028, w029, w031) | 1.6 / 1.4 % | 17.8 / 18.2 % | 17.9–18.2 % |

(Two values: seed 0 / seed 1; pooled over all held-out segments.) The shell label won on every held-out segment
(5 of 5 and 6 of 6). The extruded label sits on the no-depth baseline.

**Label-free held-out check (PHerc. 1667).** The 24 held-out 1667 nets (12 shell, 12 extruded) were run on 415 cm²
of newly traced PHerc. 1667 surface (uploaded by Will Stevens, see Credits) more than two sheet spacings (~54
voxels at 7.91 µm) from every labelled point, mostly on the same wraps as the labelled segments, with ink spots
picked by the public `ink_canonical_2um` model instead of by a person. The shell label put 0.9 % of its ink more than
half a sheet spacing away, against 18.2 % for the extruded label (no-depth baselines 19.1 % and 18.3 %), in every
fold. The shell label is just as low at spots the picker called blank (0.7 %), so this shows where the ink sits, not
how much of it is real ink.

**Controls.**
- Known answers: the scorer gets planted predictions. All ink on the labelled sheet scores 0 % (500 planted spots,
  sheet spacings 4–14 voxels); all of it one sheet spacing away scores 100 % (the 162 spots where the next sheet lies
  inside the scored depth). `python shared/run_t4.py --check` runs it in a second, with no data.
- A known model in the same measure: hecate (public 9.6 µm 3D ink model) gives 4.2 % (baseline 18.4 %) on 0139,
  5.4 % (18.3 %) on 1667 and 1.7 % (18.3 %) on the fresh 1667 surface. On the labelled segments these hecate numbers
  (and its AUCs below) come from a subset of the scored spots: the 400 spots of the earlier 0139 spot list, and on
  1667 the 40 earlier spots per segment (of 160). hecate was probably trained on these labels, so on the labelled
  segments this checks the measure, not the model.
- Frame test: without the random depth shift the shell label also gives ~0 %, but because the net learned which
  plane of the crop the sheet sits in (it fires there on an empty input and does not move when the CT is shifted by
  4 voxels). With the shift the predicted ink peak moves with the CT. This runs on every held-out segment.
- Ink detection does not change consistently: ink AUC 0.74 vs 0.75 on 1667, 0.69 / 0.68 vs 0.64 / 0.65 on 0139
  (shell vs extruded, seed 0 / seed 1); hecate gives 0.85 and 0.81 on the subset above; chance is 0.5.
- On 0139 the table is the fourth registered try. The fourth used the same nets as the third (not retrained) on a
  larger, changed set of scored spots; the first three failed for named reasons (no loss off the shell, no depth
  shift, too few scored spots).

## 2.4 µm (PHerc. 1667, level 0): label J against the usual label on five held-out segments

The same test at full resolution, with the nets released. In: the PHerc. 1667 scan `20251217075048` at level 0
(2.4 µm) rendered along each labelled segment's surface normal (128 planes), and the segment's `20260918` ink labels for
training. Out: a 3D ink probability per voxel, and at labelled ink spots the off-sheet share L with its no-depth
baseline L0. Each net was trained without one segment and scored only on that segment. The recipe is the 9.6 µm
one in 2.4 µm voxels: shell ±7.5 voxels, slab ±31.5 voxels (L is read over this slab), depth shift up to ±24 voxels;
label D puts the 2D label value on all 64 slab planes with no shift.

![One held-out site at 2.4 µm](l0/figure/site_w023.png)

*PHerc. 1667 w023 (held out), one row of one labelled ink site, from the stored outputs; the site was picked by a
rule fixed before drawing (the segment with the median J score, then the stored site closest to that segment's J
score). CT along the normal, the label (J trains ink only on this shell; D on the whole column), and the two nets'
predicted ink on the same 0-1 colour scale. Cyan: half way to the neighbouring sheet; ink beyond it counts as off the
sheet. At this site J has almost no ink at p ≥ 0.5 (52 against D's 10 886, 0.5 %; the label in each panel); its faint
band is below 0.5 and does not count, so the J panel shows where its weak output sits, not an off-sheet share (the
site's own J score, used by the picking rule, rests on almost no ink). Off-sheet share L over all 160 label sites of
w023: D 0.20 (no-depth baseline 0.21), J 0.05 (0.18); numbers in `l0/figure/site_w023.json`.*

| segment (held out) | label J: off-sheet L [95 % CI] | label D: off-sheet L [95 % CI] | no-depth L0 (D) | ink AUC J / D | fit AUC J / D (bar) |
|---|---|---|---|---|---|
| w013 | 0.014 [0.008, 0.025] | 0.139 [0.100, 0.181] | 0.119 | 0.82 / 0.81 | 0.812 / 0.752 (0.706) |
| w018 | 0.027 [0.018, 0.036] | 0.192 [0.157, 0.227] | 0.194 | 0.79 / 0.74 | 0.833 / 0.841 (0.676) |
| w023 | 0.051 [0.021, 0.101] | 0.204 [0.175, 0.232] | 0.207 | 0.78 / 0.74 | 0.743 / 0.838 (0.637) |
| w028 | 0.059 [0.041, 0.080] | 0.250 [0.224, 0.276] | 0.256 | 0.85 / 0.82 | 0.727 / 0.719 (0.628) |
| w029 | 0.054 [0.033, 0.077] | 0.280 [0.257, 0.304] | 0.288 | 0.79 / 0.80 | 0.737 / 0.913 (0.696) |
| **pooled**, 1 600 spots | **0.043** [0.033, 0.053] | **0.236** [0.221, 0.250] | 0.240 | 0.80 / 0.78 | |

All numbers are held out and come from `l0/f567/step2/results.json` (the scorer's verdict: CONFIRMED, label J lower on
5 of 5 scored segments). Spots: 160 labelled ink spots and 160 labelled no-ink spots per segment; L is read at the ink
spots, ink AUC separates ink from no-ink spots (chance 0.5).

- **Baselines and controls.** L0 is what a net with no depth information gives; label D sits on it (L/L0 0.98 pooled).
  hecate, the public 3D ink model, in the same measure: L 0.068 against L0 0.244 (positive control; hecate was probably
  trained on these labels). The scorer gets planted answers right (all ink on the sheet: L 0; one sheet away: L 1).
- **Equal training steps** (`l0/f606/results.json`, w029 only): label D nets were trained for 24 000 steps, J
  for 12 000. A D net trained for 12 000 steps also leaks (L 0.214 against J's 0.054; no-depth L0 0.213 and 0.259), though
  it is under its fit bar (0.687 against 0.696); a second D seed at 24 000 steps gives L 0.246.
- **Limits and fails.** One scroll and one scan. One seed per label on four segments (w029: two J seeds, three D
  nets). The sixth labelled segment, w031, is void: hecate failed the per-segment positive control there, so no net
  was trained for it. w028's J outputs had been read once before this test (only its D net is new). The fit bar of
  the scored runs is per segment (a no-shift control net's fit on the same patches minus 0.03: 0.628-0.706); the
  first level-0 tries used the level-2 bar of 0.80, which neither label reached at level 0 (J 0.713-0.737 on w029,
  D 0.605 on w028; training fit, `l0/f496/results.json`, F-496), so those tries were void. Label J predicts much
  less confident ink overall: its ink mass at p ≥ 0.5 is about 11 times smaller than D's at the same spots, and
  counting all predicted probability its off-sheet share is 0.127 against 0.240. L measures where the ink sits, not
  whether text becomes legible; no letters are claimed.
- **Wall time** (one RTX PRO 6000, from `l0/f567/step2/ledger.jsonl`): a J net (12 000 steps) about 2.1 h, a D net
  (24 000 steps) about 4.2 h, the held-out read of one segment about 0.6 h.

**Weights.** 13 nets (6 label J, 7 label D), 5.9 MB each, in `label-j-1667-l0-weights.tar` on the Hugging Face
model page https://huggingface.co/jo-tud/vesuvius-label-j (with a model card, `weights/MODEL_CARD.md`); `l0/weights.json` lists each file's sha256, held-out segment, label, seed,
steps and fit. Licence CC BY-NC 4.0 (trained on CC BY-NC 4.0 labels); the code is MIT.

**Repeat the stored result (one command, from a fresh clone).**

```
bash l0/repeat.sh
```

It downloads the weights (90 MB) and the stored level-0 outputs (1.4 GB: the scored net outputs, per-spot arrays
and 20 stored CT tiles) from `https://huggingface.co/jo-tud/vesuvius-label-j/resolve/main/<file>`, checks the sha256 of both files (`l0/archives.sha256`) and
of the 116 files inside them (`l0/assets.sha256`), reruns the two unchanged scorers (`l0/f567/step2/score_s2.py`,
`l0/f606/score3663.py`) and requires their `results.json` to be byte-equal to the committed ones, then reruns every
released net on its four stored CT tiles and compares with the outputs stored at training (tolerance 5e-3). From a
fresh clone this took 6 minutes with one GPU (largest weight difference 4.9e-4); without a GPU the weight step runs
on the CPU: 50 minutes in all on 12 threads, with a memory peak of 14.0 GB (allow 16 GB of RAM). It reads no new
place. If you already have the two `.tar` files, point the script at the folder that holds them instead of
downloading:

```
export LABELJ_ASSETS=/path/to/folder   # default: https://huggingface.co/jo-tud/vesuvius-label-j/resolve/main
bash l0/repeat.sh
```

It stops with `repeat: FAIL (...)` and exit code 1 when a file is missing or a check fails.

**Train and score from scratch.** The level-0 code is in `l0/` under the ids of the studies that ran it (the stored
results name them): `f485/` labels, spots, renders, the net and the fold trainer (`step1/heldout/train_fold.py --fold
<w> --arm J|D --seed <s> --steps 12000|24000`); `f496/` the first level-0 D try (fit only); `f538/` the per-segment
fit bars; `f545/` the J reads of w028 and w029; `f567/` J against D (step 1: w029; `step2/`: w013, w018, w023, w028;
`unit.sh <fold> J|D|R` runs one stage); `f606/` the equal-step and second-seed D nets. Paths are environment
variables with defaults under `data/` (`LABELJ_DATA`, and `VES2578_RUN` / `VES3416_OUT` / … per study, as in the
scripts). The full test took 25.5 GPU-hours for the four step-2 segments.
What it needs: 54.5 GB of GPU memory per level-0 training run (`l0/f485/step1/pilot_fit.json`), about 30 GB of local
disk for the 288 training blocks (`run_prep.sh`), and the S3 reads (the CT levels 0 and 2 are stored as uncompressed
128³ chunks of 2 MiB; nothing is cached between reads): 208 GB for the block prep (`prep.py`), 373 GB for each
inference pass over the 1 920 spot tiles, 75 GB for the spot profiles, 22 GB for the hecate level-2 tiles, plus 0.46
GB of level-0 meshes and 3.6 MB of labels. Together these reads touch 124 187 distinct stored chunks (260 GB).

## Data it reads

All CT and labels are read from the public Vesuvius Challenge open-data bucket
(`https://vesuvius-challenge-open-data.s3.amazonaws.com`) over https; nothing is stored in this repository.

- PHerc. 0139: volume `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr`; segments w035, w039, w040,
  w041, w044: mesh `segments/<seg>/mesh/<id>-on-20250728140407-9.362um.tifxyz`, labels
  `segments/<seg>/ink-labels/9.362um-volume-20250728140407/20260918` (`inklabels.zarr`, `supervision.zarr`, level 0).
  Segment folders are listed in `pherc0139/prep_data.py`.
- PHerc. 1667: volume `PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr`, pyramid level 2; segments
  w013, w018, w023, w028, w029, w031: mesh `segments/<seg>/mesh/<id>-on-20251217075048-2.399um.tifxyz`, labels
  `segments/<seg>/ink-labels/2.399um-volume-20251217075048/20260918` (level 2). Listed in `pherc1667/prep_data.py`.
- hecate (control and spot lists): `hecate.py` and `hecate_9.6um.pth` from https://huggingface.co/scrollprize/hecate
  into `$HECATE_DIR`.
- Label-free check only: `ink_canonical_2um` (https://huggingface.co/scrollprize/ink_canonical_2um,
  `r152_3ddec_v2_l5_epoch13.ckpt`) and the fresh 1667 surface upload by Will Stevens (see Credits), which is not
  redistributed here.
- 2.4 µm (`l0/`): the same PHerc. 1667 volume at pyramid level 0, the six segments' level-0 meshes
  (`pherc1667/fetch_meshes.py`), and their labels at level 0 (`.../ink-labels/2.399um-volume-20251217075048/20260918`,
  `inklabels.zarr/0`, `supervision.zarr/0`; read by `l0/f485/step0_labels.py`).

## Install

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Where things are

| folder | what |
|---|---|
| `shared/` | `run_t23.py` (sheet geometry, renders along the normal, CT profiles; `pr2368_band.py` finds the sheets on a profile), `run_t4.py` (leak L, no-depth baseline L0, scorer self-check) |
| `pherc0139/`, `pherc1667/` | per scroll: data prep, training (`train.py`, `heldout/train_fold.py`: the label options are `common.masks`), scored spots, inference, scorer |
| `points0139/run.py` | the 0139 spot list `points.npz` (per-point sheet spacings and hecate's output) |
| `labelfree1667/` | the label-free held-out check on fresh 1667 surface |
| `figure/` | the depth-profile figure (`depth_profile.py` from stored outputs, `plot.py` draws it) |
| `check_fold.py` | re-scores one held-out segment from stored fold outputs and compares with `results.json` |
| `l0/` | the 2.4 µm (level 0) test, see "2.4 µm": `repeat.sh`, `check_weights.py`, `weights.json`, `assets.sha256`, `archives.sha256`, `net_paths.txt`, `figure/`, and the study folders `f485/`, `f496/`, `f538/`, `f545/`, `f567/`, `f606/` |

The stored results are `pherc0139/attempt4/results.json`, `pherc1667/attempt2/results.json`,
`labelfree1667/results.json`, and at 2.4 µm `l0/f567/step2/results.json` and `l0/f606/results.json`. Folder names `attemptN/` are the registered tries; comments cite the author's internal task and
finding ids (VES-…, F-…).

## Settings (environment variables)

Every path is an environment variable with a default under `./data/`:

| variable | default | holds |
|---|---|---|
| `REPO_DATA` | `data` | 0139 meshes and labels (written by `pherc0139/prep_data.py`); 1667 meshes `pherc1667_meshes/<w>` |
| `RUN_0139` | `data/run0139` | 0139 run folder (renders, blocks, nets, outputs) |
| `POINTS_0139` | `data/points0139` | 0139 spot list `points.npz` |
| `DATA_1667` | `data/pherc1667` | 1667 level-2 meshes and labels (written by `pherc1667/prep_data.py`) |
| `RUN_1667` | `data/run1667` | 1667 run folder |
| `HECATE_DIR` | `data/models/hecate` | `hecate.py`, `hecate_9.6um.pth` |
| `RUN_LABELFREE` | `data/labelfree1667` | label-free check: run folder |
| `WILL1667_DIR` | `data/will1667/x` | label-free check: the fresh surface upload (`patch_0` … `patch_5`) |
| `TRANSFORM_2399` | `data/transform_2399.json` | label-free check: transform of the upload to scan 20251217075048 |
| `INK2UM_CKPT` | `data/models/ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt` | label-free check: spot picker |
| `INKCHECK_REPO` | `.` (repository root) | label-free prep only: checkout holding `tools/inkcheck/src` (see Limits) |
| `CPU_PY`, `GPU_PY` | `python` | interpreter the shell scripts call |
| `UFSM_IMAGE` | `ufsm` | Docker image of the ufsm reader (`points0139/run.py`) |

## Reproduce one held-out segment on one GPU (PHerc. 1667, w028)

```
export CPU_PY=${CPU_PY:-python} GPU_PY=${GPU_PY:-python}   # interpreters the steps call (see Settings)
python pherc1667/fetch_meshes.py           # 6 published meshes -> data/pherc1667_meshes
python pherc1667/prep_data.py              # level-2 meshes and labels -> data/pherc1667
cd pherc1667
./run_prep.sh                              # renders along the normal and training blocks (CPU)
./run_sites.sh                             # scored spots and per-point arrays, hecate on CPU (needs HECATE_DIR)
for s in 0 1; do $GPU_PY train.py --arm P --seed $s; done   # no-shift control nets (frame test), all segments
for arm in J D; do for s in 0 1; do        # J = shell label, D = extruded label; ~9 GPU-min each
  $GPU_PY heldout/train_fold.py --fold w028 --arm $arm --seed $s --steps 12000
done; done
$CPU_PY attempt4/infer4.py --folds w028    # the fold's nets and the control nets on the scored spots
cd .. && python check_fold.py --scroll 1667 --fold w028
```

The stored outputs for PHerc. 1667 w028 are a release asset (see "Run without a GPU"). The other stored fold outputs
(`RUN_0139`, the other 1667 segments: renders, nets, net outputs) are not published yet; for those,
`check_fold.py` and `figure/depth_profile.py` need the folders you build with the steps above.

`check_fold.py` prints L and L0 for the four nets next to the stored numbers (shell label 1.56 / 1.71 %, extruded
19.25 / 20.65 %, baselines 19.7–20.7 %). With the stored fold outputs it matches them exactly; nets trained again
will not give bit-identical numbers (GPU training is not deterministic), and how close they come has not been tested
from this tree. The full run (all folds, the no-shift control nets `train.py --arm P`, the scorer
`attempt4/score4.py`) is `run_gpu.sh` / `attempt2/run_gpu_a2.sh` then `attempt2/run_score_a2.sh`;
`attempt4/score4.py --check` runs the scorer's self-tests on the prepared data. PHerc. 0139 runs the same way from
`pherc0139/` (`prep_data.py`, `prep.py`, `attempt3/prep3.py`, `points0139/run.py`, `xseg.py`, `attempt4/sites4.py`,
`heldout/run_folds.py` at 6000 steps, `attempt4/infer4.py`, `attempt4/score4.py`).

Compute: 3D U-Net (16/32/64/128 channels), batch 16; about 4 GPU-minutes per net on 0139 (6000 steps) and 9 on 1667
(12 000 steps) on one RTX PRO 6000; the final 20 + 24 held-out nets took 1.4 + 3.7 GPU-hours.

## Run without a GPU (PHerc. 1667, w028)

One file holds the stored outputs that `check_fold.py` and the figure read for w028: the four held-out nets' outputs,
the raw CT crops around the scored spots, the per-point arrays (with hecate's output) and the level-2 meshes and
labels (836 MB, 1.1 GB unpacked; licences in `PROVENANCE.md`). From the repository root:

```
curl -LO https://github.com/jo-tud/vesuvius-label-j/releases/download/stored-1667-w028/vesuvius-label-j-1667-w028-stored.tar.gz
sha256sum vesuvius-label-j-1667-w028-stored.tar.gz   # cd62956d55460668a846a2f10b523ce86b9695e2ca6aef0867b4fa4f8b140c8e
tar -xzf vesuvius-label-j-1667-w028-stored.tar.gz    # creates data/run1667 and data/pherc1667 (the default folders)
(cd data && sha256sum -c SHA256SUMS)
python check_fold.py --scroll 1667 --fold w028
python figure/depth_profile.py --scroll 1667
```

No GPU and no download from the data bucket are needed; a CPU build of torch is enough. `check_fold.py` prints MATCH
for all four nets and PASS, and the figure script prints PASS and rewrites `figure/profile_1667.json` unchanged.
Both took under a minute on a CPU in a fresh clone with no GPU visible (`CUDA_VISIBLE_DEVICES=`).

## Run it with ink-sdk

The label-J nets do not run in ink-sdk (tested at ink-sdk commit `2df3ab50`). They are a small 3D U-Net
(16/32/64/128 channels) saved as a plain state dict, and ink-sdk has no lane for that architecture. The hecate lanes
refuse the file ("Use a released Hecate inference checkpoint"). The `canonical_2um` lane runs without an error but
loads none of the weights (0 of 58 tensors), so its output is not this model: do not use it. Use `l0/repeat.sh`,
`check_fold.py` and the `infer4.py` scripts from this repository. An ink-sdk adapter for this U-Net would make it
work; it does not exist yet.

## Limits

- Shown on two scrolls, both at ~9.5 µm. On a third scroll that cannot be named yet, the same test (8 held-out
  segments, same recipe and scoring) did not confirm the result: the shell label won 3 of 8 segments against a
  pre-set bar of 7, lost none, 1 was unclear, and 4
  were void because hecate failed the per-segment control there.
- At full resolution (PHerc. 1667, 2.4 µm, level 0) label J keeps its ink on the sheet on 5 of 5 scored held-out
  segments (pooled off-sheet L 0.043 against 0.236 for the extruded label); the sixth segment is void. See "2.4 µm"
  above for the numbers, the fit-bar change and the limits.
- The leak L reads only ±7.5 voxels around the labelled surface, the slab in which the shell label trains to 0
  off the shell; ink further out, on the neighbouring wraps, is not measured.
- Measured with this small 3D U-Net on flattened stacks, not shown in villa's ink trainer: two tries there, with its
  default optimiser and with AdamW, did not fit the training labels well enough to score (ink AUC 0.61-0.63 on its
  own training data in all eight runs, against a pre-set bar of 0.80).
- No consistent change in ink detection and no new letters: this is about keeping ink on the labelled sheet.
- On 1667 the nets needed 12 000 steps; at 6000 they under-fit the labels. The second 1667 try trained one segment's
  nets first and went on only if they passed the fit bar; that gate was checked against the frozen criteria by a
  second person only after the score (a retrospective check: it could not pick segments, seeds or reruns, and the
  scorer was unchanged).
- `points0139/run.py` also samples two community 3D ink fields for a comparison, through the `ufsm` reader
  (https://github.com/SuperOptimizer/ufsm) in Docker (image name in `UFSM_IMAGE`, default `ufsm`); it does not run without that image.
- The label-free check needs the fresh surface upload, which this repository does not include. Its prep
  (`labelfree1667/prep1.py`: renders and ink_canonical_2um spots) also imports `inkcheck`, the author's volume reader
  and ink_canonical_2um loader, which is not in this repository and not in `requirements.txt`; the scorer
  `labelfree1667/score_lf.py` and the stored spot files do not need it.
- `pherc1667/attempt2/run_score_a2.sh` writes its new score over the stored `attempt2/results.json` (compare with
  `git diff`).

## Credits

hecate (the 3D ink model used as a check) and villa (`ink_detection` native 3D training, and the sheet finder in
`shared/pr2368_band.py`, MIT, see `THIRD_PARTY.md`) by the Vesuvius Challenge and its community; the PHerc. 0139
and PHerc. 1667 ink labels from the Vesuvius Challenge open-data release 20260918; the fresh PHerc. 1667 surface:
PHerc1667 segments uploaded by Will Stevens (dl.ash2txt.org community-uploads/will, 2026-10-31;
github.com/WillStevens/scrollreading).

## Licence

Code: MIT, see `LICENSE`. The CT scans, meshes and ink labels the code reads are Vesuvius Challenge open data under
CC BY-NC 4.0 and are not part of this repository (the w028 release asset carries crops of them under the same
terms); hecate and ink_canonical_2um are fetched from their Hugging Face pages under their own terms.

The 2.4 µm weights (`label-j-1667-l0-weights.tar` on https://huggingface.co/jo-tud/vesuvius-label-j) are released under **CC BY-NC 4.0**: they were
trained from scratch (no pre-trained model) on the CC BY-NC 4.0 labels and CT above. The stored level-0 outputs
(`label-j-1667-l0-stored.tar`) carry crops of the CT and hecate's outputs at the scored spots under the same terms
(hecate: MIT). Licence and source of every input: `THIRD_PARTY.md` and `PROVENANCE.md`.
