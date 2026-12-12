# RASC v2 pilot v5 — autonomous download report

Generated 2026-11-16 05:43:04 local.

## Verification problems
- completion.json missing
- selection.json missing
- expected 6 pilot summaries, found 0

## Recovery verified 2026-11-18

- The problems above describe the incomplete original download, not failed v5 training.
- Kaggle version-specific status `/5` is `COMPLETE`.
- Recovered 87 original files under `results/rasc_v2/kaggle_v5_recovered_20261118/original_outputs/rasc_v2/`.
- Verified all 6 run summaries report completion of 15 epochs, each has a nonempty `best.pt` and a 15-row epoch log, and `completion.json`, `selection.json`, and `paired_validation.json` are present.
- Selected `pilot_full_g1_p0.5_s0`: clean-val macro-F1 0.6252018606 and heavy-val 0.5766683831, versus uniform-KL reference 0.6152816395 and 0.5737132178. These are one-training-seed validation-development results, not final generalization evidence.
- Output listing includes cached training images; the default 20-file pagination caused earlier download timeouts. Recovery used CLI `--page-size 200 --file-pattern '^rasc_v2/'` on version `/5`.
