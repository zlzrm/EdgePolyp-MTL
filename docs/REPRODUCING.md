# Reproducing EdgePolyp-MTL

## Environment

The study used Windows, Python 3.13.5, PyTorch 2.8.0 with CUDA 12.6, and an RTX 4060 Laptop GPU with 8 GiB of VRAM. The training scripts require CUDA. The architecture audit and architecture figures run on CPU.

From the repository root, using an activated Python 3.13 environment, install the study's PyTorch and torchvision builds followed by the Python packages. A compatible NVIDIA driver is required for training.

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The requirements use the headless OpenCV wheel because the code needs image I/O and processing. The study used OpenCV 4.12.0.88. The legacy manuscript export additionally requires Pandoc on PATH and `python-docx`.

## Prepare the data

- Download **BKAI-IGH NeoPolyp** from its [Kaggle competition data page](https://www.kaggle.com/competitions/bkai-igh-neopolyp/data) after accepting the applicable rules. Extract into `data/raw/bkai-igh-neopolyp/`, retaining the original subdirectories, including `train/`, `train_gt/` and `test/`. The audit builds five stratified folds from the labelled training images using seed 42. The test portion is excluded from the cross-validation analysis.
- Download **Kvasir-SEG** from the [Simula dataset page](https://datasets.simula.no/kvasir-seg/) and extract into `data/raw/kvasir-seg/`. The audit recognizes either `Kvasir-SEG/images/` and `Kvasir-SEG/masks/` inside that directory or `images/` and `masks/` directly inside it.

```powershell
python -X utf8 scripts/audit_bkai.py
python -X utf8 scripts/audit_kvasir.py
```

The audits generate `data/processed/bkai_5fold.csv` and `data/processed/kvasir_seg_index.csv`. Check for `READY` for both datasets. BKAI image-level positives contain at least one neoplastic annotation. Kvasir is a zero-shot segmentation evaluation.

## Train, evaluate, and benchmark

To run the locked M1 model on just fold 0 as a first check, use:

```powershell
python -X utf8 scripts/run_5fold_ablation.py --model M1_plus_lbadd --fold 0
```

The full study pipeline is below. The first command also covers M1 fold 0 and reuses it if its checkpoint and results verify. Complete and summarize the ablation runs before starting the baseline runs. The baseline runner records hashes of the ablation archive when it first starts.

```powershell
python -X utf8 scripts/run_5fold_ablation.py
python -X utf8 scripts/summarize_cv5_stats.py
python -X utf8 scripts/summarize_cv5_stats.py --m1-final
python -X utf8 scripts/run_cv5_baselines.py
python -X utf8 scripts/summarize_cv5_baselines.py
python -X utf8 scripts/benchmark_all_models.py
```

The runs use five folds and 50 epochs per fold. The training code uses the published ImageNet initialization where configured, verifies the MobileNetV3 weight file, and saves each fold's best checkpoint. MobileNetV3 is fetched via `curl.exe` on Windows or `curl` elsewhere when `outputs/checkpoints/mobilenetv3_large_100_ra-f55367f5.pth` is absent. ResNet50 has a separate pretrained initialization. EGE-UNet is trained from scratch. Run the deployment benchmark with training idle. Timings depend on hardware and software.

## Rebuild statistics and figures

```powershell
python -X utf8 scripts/build_m5_stats_report.py
python -X utf8 scripts/export_qualitative_cases.py
python -X utf8 scripts/plot_m5_figures.py
python -X utf8 scripts/plot_m6_arch_figures.py
```

The statistics and result plots read the local five-fold and out-of-fold archives, and the qualitative export also reads the datasets, caches and best checkpoints. Fig 6 is generated locally from the case exports. Fig 1–2 can be rebuilt on CPU from a fresh clone using the benchmark snapshot in `results/`. A newly generated benchmark under `outputs/metrics/cv5_baselines/` takes precedence if available.

The CSV tables in `results/tables/` are copies of the study's M5 aggregate summaries. The figure masters in `results/figures/` include PNG and PDF for Fig 1–5. Local run outputs and generated receipts use the ignored `outputs/` and `docs/receipts/` directories.

## Older experiment utilities

`scripts/train_eval.py` and `scripts/fold0_diag.py` are the original Fold 0 pilot and diagnostic utilities. `scripts/receipt_m4_05.py` is the original experiment receipt workflow and expects a complete local archive. `scripts/export_manuscript_docx.py` expects a local manuscript and all six locally generated figures. These utilities are retained as source for the study history.
