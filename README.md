# Artifact-Consistent Learning for Robust and Imbalance-Aware Skin Lesion Classification (CO3133)

DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) + LoRA (`r=8, alpha=16, target_modules=["qkv"], modules_to_save=["head"]`; **150,536 / 21.78M trainable parameters = 0.69%**) for 8-class ISIC 2019 dermoscopy classification under synthetic clinical artifacts (`hair`, `ruler`, `ink`, `vignette`) and out-of-domain smartphone evaluation (`PAD-UFES-20`).

## Project Structure

```text
dl-btl/
├── README.md                  # Setup, reproduction commands, citations
├── requirements.txt           # Verified Python package versions
├── src/                       # Core modules (models, losses, evaluation, attention)
│   ├── artifacts.py           # Synthetic hair, ruler, ink, vignette generator
│   ├── train.py               # Unified trainer (baseline, proposed, ablations)
│   ├── eval_ckpt.py           # Inference on ISIC val/test (clean/light/heavy) & PAD-UFES-20
│   ├── evaluate.py            # Standalone CSV scorer (macro-F1, MEL recall, balAcc, AUROC, ECE)
│   └── analyze_attention.py   # Last-block CLS attention maps & top confusion pairs
├── scripts/                   # Data split, batch test suite, figure & table scripts
│   ├── make_split.py          # Lesion-grouped 85/15 split + non-UNK official test
│   ├── prepare_external_data.py
│   ├── run_test_suite.py
│   ├── aggregate_results.py
│   └── generate_figures.py
├── data/
│   ├── split.csv              # 21,531 train / 3,800 val / 6,191 test (0 lesion overlap)
│   └── isic2019_256/          # 25,331 resized 256x256 images + official S3 GroundTruth/Metadata
├── notebooks/
│   └── smoke_dinov2_lora.ipynb
├── infra/kaggle_kernels/      # Archived Kaggle T4 experiment runner configs
├── results/                   # 21 checkpoints (best.pt), epoch logs, metrics JSONs, test preds
└── report/
    ├── REPORT.md              # Vietnamese progress report; final submission must be English LNCS
    └── figures/               # Charts & attention maps referenced by REPORT.md
```

## Environment & Hardware

Verified on **Google Colab Pro (NVIDIA L4 24GB)** and **Kaggle (NVIDIA Tesla T4 16GB)**:
- Python `3.13.16`, `torch==2.14.1+cu130`, `torchvision==0.29.1`, `timm==1.0.31`, `peft==0.21.2`, `scikit-learn==1.6.1`, `numpy==2.4.6`, `pillow==11.3.0`.
- Install: `pip install -r requirements.txt` (on Colab/Kaggle, remove preinstalled `torchao < 0.16` via `pip uninstall -y torchao` before importing `peft`).

## Reproducing Experiments

```bash
# 1. Verify synthetic artifact generator & deterministic split
python src/artifacts.py
python scripts/make_split.py --data_dir data/isic2019_256 --out data/split.csv --seed 0

# 2. Baseline (weighted CE, seeds 0, 1, 2)
python src/train.py --run_name baseline_seed0 --seed 0 --epochs 15 --batch 64 --lr 1e-3 \
  --weighted_ce --weight_pow 0.5 --bf16 --workers 4

# 3. Proposed method (artifact consistency KL + logit adjustment, tuned on val: tau=0.5, lam=1.0)
python src/train.py --run_name proposed_tau0.5_seed0 --seed 0 --epochs 15 --batch 64 --lr 1e-3 \
  --tau 0.5 --lam 1.0 --art_prob 1.0 --art_sev mixed --bf16 --workers 4

# 4. Evaluate checkpoint or aggregate multi-seed tables
python src/eval_ckpt.py --ckpt results/proposed_tau0.5_seed0/best.pt --fold test --bf16 \
  --data data/isic2019_256_test --split data/split.csv
python src/evaluate.py --pred results/proposed_tau0.5_seed0/pred_test_heavy.csv --gt data/split.csv --restrict test
python scripts/aggregate_results.py --runs_dir results --fold test
```

## Main Results (ISIC 2019 Test, `n=6,191`, mean ± std across 3 seeds)

| Method (`n=3`) | Clean macro-F1 / balAcc / MEL rec | Heavy macro-F1 / balAcc / MEL rec | Drop Clean→Heavy (F1) |
|---|---|---|---|
| Baseline (weighted CE) | `0.5819 ± 0.0129` / `0.5695` / `0.6684` | `0.4841 ± 0.0197` / `0.4712` / `0.5888` | `-0.0978` |
| **Proposed (`τ=0.5, λ=1.0`)** | **`0.6052 ± 0.0219`** / `0.5963` / **`0.7099`** | **`0.5721 ± 0.0141`** / `0.5626` / **`0.6945`** | **`-0.0331`** |
| **Proposed (`τ=1.0, λ=1.0`)** | `0.5972 ± 0.0093` / **`0.6315`** / `0.7026` | `0.5652 ± 0.0053` / **`0.5932`** / `0.6830` | **`-0.0320`** |

See `report/REPORT.md` for full validation tuning, ablations, per-artifact breakdown, PAD-UFES-20 cross-domain evaluation, attention visualization, and limitations.

## Data Attribution & Licenses

- **ISIC 2019** (CC-BY-NC 4.0): aggregate data requires citing **BCN_20000** (Hernández-Pérez et al., *Sci. Data* 2024), **HAM10000** (Tschandl et al., *Sci. Data* 2018), and **MSK / ISIC 2017–2018** (Codella et al., `arXiv:1710.05006`, `arXiv:1902.03368`).
- **PAD-UFES-20** (CC-BY 4.0): Pacheco et al., *Data in Brief* 2020 (`doi:10.1016/j.dib.2020.106221`).
- **Pretrained Backbone**: DINOv2 ViT-S/14 (`timm`) adapted with `peft` LoRA. All training, artifact synthesis, evaluation, and analysis code was implemented for this coursework project.

## RASC v2 — independent method development

All tables above are **historical**, not RASC v2 results. Test/PAD have already
been inspected; later results there are exploratory, not an untouched holdout.
The new trainer fixes unseeded artifact randomness, retains explicit-RNG pixels,
refuses existing run directories and saves source/split hashes and runtime versions.

`src/consistency.py` weights KL by the detached probability of the **true label**.
Optional patch cosine consistency uses `1 - average_pool(renderer_influence)`:
it protects less-affected patches, not a known lesion region. Clean targets detach;
the shared network still changes. No EMA, segmentation network or extra forward.

```bash
# Focused numerical, gradient, mask, accumulation and paired-ID checks
python -m unittest discover -s tests -v

# Real pretrained model backward + saved-head/LoRA gradients + checkpoint reload
python scripts/smoke_rasc.py --data data/isic2019_256/train-image/image \
  --split data/split.csv --out results/rasc_v2/smoke_new

# Six seed0 pilots, fifteen epochs each; dry-run unless --execute is supplied
python scripts/run_rasc_protocol.py --stage pilot \
  --data data/isic2019_256/train-image/image \
  --manifest results/rasc_v2/pilot_manifest.json

# After every pilot and its val exports have completed
python scripts/select_rasc.py --manifest results/rasc_v2/pilot_manifest.json \
  --split data/split.csv --out results/rasc_v2/selection.json
```

For T4 use `--fp16`, not `--bf16`; protocol defaults to microbatch16 × accumulation4.
Weighted CE retains its original class-weight normalization and requires accumulation1.
Partial accumulation windows normalize by their actual sample count. The new
full-data protocol retains the final partial batch; historical runs are not rerun.

Hyperparameters: global `{0.5,1}`, patch `{0.1,0.5}`, tau0.5. Select heavy-val F1
subject to at most0.01 clean-val loss against a fresh uniform-KL reference;
ties use clean F1, smaller patch then global weight. No heavy-val gain means
a negative pilot and no automatic multi-seed submission.

After a positive pilot, `--stage frozen --selection <selection.json>` creates
the four-method × three-training-seed protocol. `leaveout_pilot --held_out hair`
selects on only the other three artifact types; `leaveout --held_out hair
--selection <matching-selection.json>` creates its two-method × three-seed runs.
Repeat for ruler/ink/vignette. Do not reuse all-types tuning for held-out-type claims.
These stages are **not automatically executed**. Frozen evaluations use renderer
seeds42/43/44; keep renderer and training-seed variability separate:

```bash
python scripts/summarize_rasc.py --manifest <frozen-manifest.json> \
  --split data/split.csv --out <seed-summary.json>
python scripts/analyze_robustness.py --reference <reference-run> --candidate <full-run> \
  --split data/split.csv --fold val \
  --metadata data/isic2019_256/ISIC_2019_Training_Metadata.csv --out <paired-report.json>
```

Paired analysis rejects missing/duplicate/extra IDs and resamples whole lesion
groups; absent lesion IDs become documented image singletons. Its CI is conditional
on trained models, **not** uncertainty over training seeds. Optional `--annotations`
takes human/public `image,artifact` labels; no real-artifact claim without them.

Local proof: real pretrained DINOv2+LoRA CPU backward, nonzero adapter/head gradients,
checkpoint reload max absolute logit error0.0; actual tiny trainer/accumulation
completed. GPU proof on a Colab T4: fp16 smoke passed (initial GradScaler overflow
skips are standard warmup), 512-image benchmark ~7.9–8.3s ⇒ ~333–347s/full epoch,
six15epoch runs forecast ≈8.8 GPU-hours (`results/rasc_v2/colab_benchmarks.json`).
Kaggle runner: `infra/kaggle_kernels/rasc_v2_pilot/`; private code dataset,
validation-only jobs, 12h wall cap, 24 assigned-GPU-hour budget (raised twice after
measurement: 8→10 after Colab T4, 10→24 after Kaggle mount-I/O; recorded in
`results/rasc_v2/submission_status.json`). Two GPU lanes run 3 configs each. It
measures throughput and refuses the six-run pilot if the forecast cannot fit.
Never treat partial runs as complete. See `report/REPORT.md` for pilot status.

### Frozen three-seed stage (submitted 2026-11-18)

The recovered v5 selection freezes global weight1, patch weight0.5 and tau0.5.
The private notebook `nguyenhuuthoi/dl-btl-rasc-v2-frozen-three-seed-validation/1`
runs four methods × training seeds0/1/2, fifteen epochs, with renderer seeds42/43/44
on validation only. It uses T4×2, fixed fp16, batch32 × accumulation2 and a
20 assigned-GPU-hour cap. No test/PAD tuning or automatic duplicate submissions.

`results/rasc_v2/frozen_submission_20261118.json` records the actual returned
notebook slug/version and source hashes. The shared runner is linked from
`infra/kaggle_kernels/rasc_v2_frozen/`; MCP uploads require a materialized snapshot
because its source-containment check deliberately rejects an outward symlink.

`infra/kaggle_kernels/rasc_v2_frozen/watch.py` watches that exact recorded version
and downloads/verifies all12 runs on completion under
`results/rasc_v2/kaggle_frozen_v1/`. Run it with the isolated Kaggle Pool Python.
Automatic collection needs the local watcher to remain running; cloud training
continues independently. Cached training images are removed before successful
export. For manual collection, use `kaggle kernels output <recorded-ref>/1
--page-size 200 --file-pattern '^rasc_v2_frozen/' --path <new-directory>`.


### DKD + logit adjustment pilot (2026-12-06)

Experimental loss comparison, not a validated improvement or a claim of first use.
`src/train.py --consistency dkd --lam 1 --dkd_alpha 1 --dkd_beta 1
--dkd_temperature 1 --tau .5 --art_prob 1` replaces ordinary KL with
target/rest binary KL plus conditional non-target KL. Targets detach; CE uses
train-only log priors while consistency uses raw logits. Default KL is unchanged.
This adapts [DKD (Zhao et al., CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.html),
combined with [logit adjustment (Menon et al., ICLR 2021)](https://arxiv.org/abs/2007.07314);
the bounded literature search found no direct match for this dermoscopic two-view
combination, which does not establish novelty.

`infra/colab/dkd_pilot.py` runs a fresh Colab T4, validation-only seed0 pilot:
two-view CE+LA, KL+LA, DKD(beta1)+LA, DKD(beta4)+LA, DKD(beta1) without LA.
All use the same synthetic renderer, split, initialization seed, effective batch64,
15epochs, alpha1 and temperature1. It does not test real lesion-pair consistency.
Checkpoint selection uses clean-val F1. Candidate selection uses mean heavy-val F1
over renderer seeds42/43/44, requiring a gain over fresh KL+LA and at most0.01
clean-val F1 loss. One seed is exploratory, not evidence of training-seed stability.
The runner records hashes/configs, checks the loss and real tiny trainer first,
refuses a forecast beyond8allocated-GPU-hours, and archives partial outputs on error.
Colab dependencies retain its installed CUDA torch; exact versions are saved per run.

Observed status: focused consistency/training/DKD tests and real trainer smoke
passed on Colab. The T4 cost gate forecast11.94h and refused full training;
L4 forecast7.17h and proceeded. The retained local log shows four methods
finished training and all three renderer evaluations, followed by the start of
`dkd_b1_no_la`. The L4 session subsequently disappeared; server session listing
and named-session retrieval found no active runtime. No L4 metric table or
checkpoint archive was recovered, so no DKD-versus-KL quality claim is supported.
Only the T4 smoke archive, source bundle and orchestration logs are retained under
`results/dkd_pilot_20261206/`. The stale supervisor was cancelled; no rerun was
started. Future cloud execution must persist outputs after each method rather
than relying only on a final VM-local archive.

