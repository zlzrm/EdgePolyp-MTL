# EdgePolyp-MTL

EdgePolyp-MTL is a research prototype for simultaneous polyp segmentation and image-level classification in colonoscopy images. It uses a shared MobileNetV3-Large encoder, a lightweight boundary-aware decoder (L-BADD), and a global-average-pooling classifier. The model returns segmentation logits and a logit for `neoplastic_present`. Converting the model with `to_deploy()` removes the auxiliary edge head and retains the boundary gate.

![EdgePolyp-MTL system overview](results/figures/fig1_system_overview.png)

## Reported results

| Model | BKAI mDice | BKAI AUC | Kvasir-SEG mDice | ORT CPU FPS |
| --- | ---: | ---: | ---: | ---: |
| EdgePolyp-MTL 352 | 0.870504 ± 0.011710 | 0.935261 ± 0.014594 | 0.742358 ± 0.022904 | 149.13 |
| EdgePolyp-MTL 256 | 0.851008 ± 0.010710 | 0.923043 ± 0.019814 | 0.742833 ± 0.014617 | 240.25 |
| Vanilla-MTL 352 | 0.869173 ± 0.016489 | 0.930457 ± 0.011531 | 0.708401 ± 0.028076 | 161.26 |

Dice and AUC are fold means ± sample SD. Throughput was measured with batch size 1 using the fold-0 checkpoint and ONNX Runtime CPU FP32 on the study machine. Timing covers model inference.

The BKAI label is derived from endoscopist annotations. Five-fold splits are at the image level, and patient independence was unverified. Kvasir-SEG was evaluated for segmentation and was used during architecture comparison. This repository contains research code.

## Repository layout

- [src/](src/) contains models, datasets, losses, training, evaluation and ONNX code.
- [configs/](configs/) contains the original experiment configurations.
- [scripts/](scripts/) contains data audits, cross-validation, benchmarks, statistical reporting and figure generation.
- [results/](results/) contains the archived aggregate tables, the fold-0 deployment benchmark and figures 1–5 from the study.
- [Reproducing the experiments](docs/REPRODUCING.md) documents dependencies, download sources, data layout, commands and required local artifacts.

## Quick architecture check

After installing the dependencies in [the reproduction guide](docs/REPRODUCING.md), run from the repository root.

```powershell
python -X utf8 scripts/plot_m6_arch_figures.py --audit-json
```

This CPU check instantiates the locked M1 model, probes the encoder at 352×352 and 256×256, and verifies the deployment conversion. It uses generated input tensors and needs neither datasets nor trained checkpoints. To render Fig 1 and Fig 2 into `outputs/figures/`, run the same command without `--audit-json`.

## Data and third-party implementations

Obtain the datasets from their original providers using the links in the [reproduction guide](docs/REPRODUCING.md). This repository ships aggregate results and diagrams. Dataset files, per-image forecasts, case images, and trained weights are acquired or generated separately. The B3 baseline is an independent EGE-UNet implementation with its reference source identified in [baselines.py](src/models/baselines.py).
