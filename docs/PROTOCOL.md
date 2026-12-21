# Experiments and evaluation

[README](../README.md) · [Environment and inputs](SETUP.md) · [Configuration](../config.yaml)

This guide covers **DroneVehicle + COMO**. The same frozen COMO detector supplies the features for CamoShift and scores both the clean and modified pairs. Use the same detector checkpoint, adapter, split and thresholds when comparing runs.

## From equations to code

| Equation | Implementation | Behavior |
| --- | --- | --- |
| Eq. 1 | [Adapter](../camoshift/models/adapter.py), [EOT](../camoshift/modules/eot.py), [patch geometry](../camoshift/modules/patch_manager.py) | A shared geometric transformation acts on RGB, IR and alpha. The adapter maps each visible pixel to a single IR intensity. |
| Eqs. 2–6 | [SCM](../camoshift/modules/scm_losses.py), [joint training](../train_camoshift.py) | Style, content, color, TV, SSIM and LPIPS use the transformed visible patch. Detection is scored on the aligned pair. |
| Eqs. 7–9 | [OSDM](../camoshift/modules/osdm.py), [LaMa](../camoshift/models/lama_inpainter.py) | The level depends on the geometric mean of box dimensions. The offset head sees the corresponding IR RoI. Each axis is bounded by 1.5 times the selected stride. |
| Eqs. 10–12 | [Region losses](../camoshift/modules/osdm.py) | Mean cross-modal cosine similarity at the original location, fused-feature standard deviation over the union of both locations, and an L1 offset penalty normalized by stride. |
| Eqs. 13–16 | [HarAdv](../camoshift/modules/haradv.py), [gradient test](../tests/test_training.py) | The attack and cost weights each depend on a detached loss from the other branch. |
| Eq. 17 | [Metrics](../camoshift/eval/metrics.py), [protocol tests](../tests/test_evaluation.py) | A detection at either location prevents a strict success. |

Joint training uses **Adam for 50 epochs**, feature strides of 8, 16 and 32, and a displacement multiplier of 1.5. See [config.yaml](../config.yaml) for all settings.

| Setting | Default |
| --- | --- |
| Initialization | Seed 2025 · random 300 × 300 RGB patch · fresh offset head |
| Style reference | Your image at `assets/styles/style_1.png` supplies the Gram loss target. The content and color terms use visible object crops. |
| Adapter | [CDUPatch approach](https://doi.org/10.1145/3746027.3755188), fitted locally and frozen for joint training. See [data options](SETUP.md#3-supply-or-fit-the-adapter). |
| Adam learning rates | RGB patch 0.01 · offset head 0.0002 |
| Batch size and gradient clipping | 4 pairs · maximum gradient norm 1.0 |
| Patch mask | Fixed, initially opaque. Geometry transforms the mask together with RGB and IR. |
| Training EOT | Rotation ±15°, no shear, scale 0.8–1.2 and translation up to 10% per axis |
| Recomposition | 15 × 15 Gaussian kernel with σ = 5 |

- The visible patch starts at 300 × 300 pixels. Its pasted side is half the shorter box dimension. Placement is horizontally centered and uses 20% of the available vertical margin. The default covers rasterizable targets down to one pixel.
- For strides 8, 16 and 32, κ is 2.5. Ties select the larger stride. RoIAlign produces 3 × 3 features with channel padding for a shared offset head.
- LaMa takes the patched IR frame by default. Use `--background-input original` during evaluation to pass the original IR frame. Background caching is off by default. Objects share one inpainted background and are placed in ascending order of their lower box edges.
- Masks are clipped to the canvas. Original and shifted boxes retain their continuous coordinates for scoring. The shifted box is the original box plus its predicted two-dimensional offset.
- COMO emits class scores without a separate objectness channel. Both detection losses average the target-class score over the selected predictions before NMS. An empty set contributes zero.
- SCM (Eq. 5) keeps up to 10 predictions per target with IoU ≥ 0.3, ranked by IoU. The two `scm_anchor_*` settings apply only to SCM.
- For OSDM (Eq. 11), every prediction with positive overlap at the original or shifted position contributes once per target. There is no top-k limit in this branch.
- Random EOT is active during training. Evaluation uses the learned patch and deterministic placement. Compared runs should share the data manifest, class order, preprocessing, weights, protocol and thresholds.

## Training and ablations

The optional one-batch smoke test below checks installation and tensor shapes. It writes to a separate directory. For the full experiment, use the 50-epoch command that follows.

```bash
python train_camoshift.py --epochs 1 --max-steps 1 --limit-samples 4 --save-dir runs/smoke
python evaluate.py --checkpoint runs/smoke/checkpoints/camoshift_latest.pth \
  --manifest manifests/test.json --limit 4 --save-vis 1 --output-dir runs/smoke_eval
```

Training writes `resolved_config.yaml`, `metrics.jsonl`, previews in `visuals/` and checkpoints in `checkpoints/`. The resolved configuration records the active Adam learning rates.

The 50-epoch run starts with a random texture and a fresh offset head. The style image supplies the VGG Gram target only. It is never copied into the initial patch. All valid training boxes are eligible. The legacy 50-box cap applies only at evaluation.

```bash
python train_camoshift.py --config config.yaml --ablation-preset full
```

**Optional initialization.** To initialize the texture from a local RGB or RGBA tensor, set `attack.init_patch` in a local configuration or pass `--init-patch`. The imported alpha channel, if present, supplies the mask. The head and optimizer start fresh. Use `--learnable-alpha` to optimize the mask as well.

```bash
python train_camoshift.py --config config.yaml --ablation-preset full \
  --init-patch ./weights/my_patch.pth --save-dir runs/from_patch
```

`--init-weights` imports a compatible patch and RoI head with a new optimizer. To continue a run, load its original configuration and use `--resume` with its checkpoint. This restores the saved Adam rates and requires the original mask setting. The epoch limit is the total epoch count. Choose one initialization flag. An explicit flag takes precedence over `attack.init_patch`.

Use each row as a separate experiment. Match the training preset to the evaluation mode, since the evaluation mode controls which branches run.

| Table 2 preset | Evaluation mode | Components |
| --- | --- | --- |
| `rgb_only` | `rgb_only` | RGB patch |
| `ir_ada_only` | `patch_only` | RGB patch and IR adapter |
| `scm_only` | `patch_only` | Adapter and camouflage |
| `no_haradv` | `full` | SCM and OSDM with static weights |
| `full` | `full` | SCM, OSDM and HarAdv |

```bash
python train_camoshift.py --ablation-preset scm_only --save-dir runs/scm_only
python evaluate.py --mode patch_only --checkpoint runs/scm_only/checkpoints/camoshift_latest.pth \
  --manifest manifests/test.json --output-dir runs/scm_eval
```

To use a style image from another location, pass its path with `--style-path` when starting a new run.

## Evaluation protocol

The default evaluation in [evaluate.py](../evaluate.py) resizes paired inputs to 640 × 640, performs class-aware NMS (score > 0.01, NMS IoU 0.45) and reports class-aware and merged-class metrics. AP50 uses the original ground truth at IoU 0.50 across the surviving confidence ranking.

For Strict-ASR, the denominator is the number of objects detected in the clean pair. A prediction matches with IoU ≥ 0.50 and confidence ≥ the selected cutoff. Each object is checked independently. The same prediction can match multiple ground truths. Class-aware scoring also checks the class. Standard scoring uses the same clean and attacked threshold for each cutoff in `eval.asr_conf_thresholds`. The result is undefined when there are no clean hits.

A clean hit belongs to exactly one group after the intervention.

| Group | Original hit | Shifted hit | Counts toward Strict-ASR |
| --- | --- | --- | --- |
| Original hit | Yes | Either | No |
| Shifted only | No | Yes | No |
| Both missed | No | No | Yes |

Conventional ASR combines the last two rows. Without a shift the locations coincide and the two rates agree.

## Legacy evaluation

`--legacy-eval` (alias `--paper-eval`) sorts labels by descending area and keeps up to 50 per image **before synthesis**. Zero-area labels remain eligible. The evaluator skips patches smaller than one pixel, merges classes after class-aware NMS and saves per-image predictions.

```bash
python evaluate.py --checkpoint runs/paper_full/checkpoints/camoshift_epoch_050.pth \
  --manifest manifests/test.json --legacy-eval --output-dir runs/legacy \
  --strict-clean-conf 0.25 --strict-attacked-conf 0.50
```

Legacy Strict-ASR defaults to 0.25 for clean detections and 0.50 for attacked detections. Set both flags to 0.50 for a symmetric comparison. The evaluator records thresholds and counts in `eval_results.json`. Use a fresh output directory for each run. The evaluator stops if `metrics_inputs.jsonl.gz` already exists.

Check the valid pair count, exclusions and manifest hash when comparing runs.

## Appearance

`stealth.patch_region` compares corresponding clean and final visible rectangles at the actual pasting coordinates. Each placement counts once. Overlapping rectangles may share pixels. The implementation resizes both crops to 128 × 128 with bilinear interpolation, then computes SSIM with an 11-pixel window and VGG LPIPS.

`stealth.gt_box` and `stealth.full_image` are separate diagnostics. `patched_object_region` is an alias for `gt_box`. Empty crop groups have count zero and null scores. Use `--no-stealth` to skip these metrics.
