# Glaucoma Screening — Implementation

Open `glaucoma_screening.ipynb` in Google Colab (File → Upload notebook, or upload it to Google Drive and open with Colaboratory) and run top to bottom.

## Before you start
1. **Register for REFUGE/REFUGE2** at https://refuge.grand-challenge.org/REFUGE2Download/ if you haven't — this can take a day or two to approve, so do it first.
2. Get a Kaggle API token: kaggle.com → Settings → API → **Create New Token** (gives you a `KGAT_...` token). You'll paste it into a hidden-input prompt when the notebook's Section 4.1 cell asks for it — nothing gets written into the notebook file itself, so it's safe to keep committing this notebook to git.

## Where to download each dataset

| Dataset | Link | Access |
|---|---|---|
| G1020 | https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets | Kaggle account (free) — downloaded automatically once your API token is pasted in; `--force` re-downloads if a previous attempt left an incomplete copy |
| RIM-ONE DL | https://github.com/miag-ull/rim-one-dl | Open, but the GitHub repo itself holds only code/docs — the real images come from the Google Drive zip linked in its README, fetched automatically via `gdown` |
| ACRIMA | https://figshare.com/s/c2d31f850af14c5b5232 | Open, no account needed — download `Database.zip` and upload it to Drive (Section 4.4) |
| REFUGE (training corpus) + REFUGE2 (external validation) | one download, from the HDMI Lab iChallenge Google Drive link off https://refuge.grand-challenge.org/REFUGE2Download/ | Registration required |

**Note on REFUGE/REFUGE2:** only one zip (`refuge2_raw.zip`) is needed. The official REFUGE2 package bundles the original REFUGE 2018 data (1,200 images) as its `Training` split and 400 new images as its `Validation` split. `Training` feeds into the main training corpus (Section 5, as source `"refuge"`); `Validation` is reserved untouched for external validation (Section 15, as `"refuge2"`).

## What each section does
| Section | Purpose |
|---|---|
| 0–3 | GPU check, installs, Drive mount, config (matches Table 3.3) |
| 4 | Downloads G1020 and RIM-ONE DL automatically; ACRIMA and REFUGE/REFUGE2 need manual upload to Drive |
| 5 | Builds one unified manifest CSV across all four sources — **run the inspection cell first and check its printed folder tree**, since exact layout can only be confirmed after download. Includes a self-checking ACRIMA parser (see below) |
| 6 | Disc/cup-aware preprocessing (mask-based crop where available, brightness-based fallback otherwise) |
| 7–11 | Function definitions only (dataset pipeline, CBAM model, class weights, training, evaluation) — nothing trains yet |
| 12 | `run_pipeline(df, tag)` — per supervisor guidance, runs **2-fold cross-validation at an 80/20 train/test split per fold** (not a single static split): trains and evaluates the full model twice, on two independent 80/20 stratified splits (different random seed each time), and returns the mean ± standard deviation across both folds. Each fold further carves 15% off its 80% train share for validation/early-stopping, so the effective split per fold is roughly train 68% / val 12% / test 20%. This roughly doubles training time/cost per dataset compared to the old single-split approach |
| 13 | **Individual runs** — calls `run_pipeline()` once per dataset (ACRIMA, G1020, RIM-ONE DL, REFUGE); each one now trains twice (2 folds) and the printed summary shows mean ± std to compare against each one's literature baseline in Chapter 2, Table 2.1. A dataset that's empty, or that comes out as a single class (a sign its labels are wrong, not that the real data is that skewed), is skipped and flagged rather than trained on |
| 14 | **Combined ("general") run** — calls `run_pipeline()` once more on all four pooled together; aliases its outputs back to `model`/`test_df`/etc. so sections 15+ keep working unchanged |
| 15 | External validation on REFUGE2's held-out Validation split (never trained on) |
| 16 | Grad-CAM visualisation |
| 17 | TFLite conversion + size/inference benchmarking |
| 18 | Saves everything to Google Drive |

Run order matters: finish Section 5 (manifest) for all four sources first, then **13 before 14** — the individual per-dataset results are what you compare against the literature table; 14 is the final deployed model.

## A real bug this caught, and how Section 5 now guards against it
A real Colab run found the ACRIMA parser's `'_g_' in filename` rule matching **every single image** in the figshare download (703 glaucoma, 0 normal) — obviously wrong, since the real dataset is 396 glaucoma / 309 normal (Diaz-Pinto et al., 2019). The real per-file naming convention for this figshare copy isn't documented anywhere findable, so rather than guess again, Section 5's ACRIMA block now:
1. Checks for a label file (`.txt`/`.csv`/`.xls`) sitting next to `Images/`, in case the real labels live there instead of in filenames.
2. Prints 15 real sample filenames, so the actual convention is visible.
3. Tries three filename heuristics and only commits whichever one (if any) produces a split within ~15% of the known 396/309 ratio — if none do, it adds nothing and tells you to look at the printed filenames rather than silently training on wrong labels.

If this still can't find a working rule, run it in Colab and send back what the sample filenames actually look like.

## Switching backbones
Set `CONFIG['backbone']` to `'MobileNetV3Small'` instead of `'EfficientNetB0'` to compare the two, as your methodology proposes testing both.
