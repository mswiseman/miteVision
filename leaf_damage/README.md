# Mite leaf damage classification

Binary VGG16 classification of healthy versus mite-damaged leaf image patches, with patch-level evaluation, gradient-based attribution, and sliding-window mapping of whole leaf disks. Adapted from the legacy binary classification implementation in [mildewVision](https://github.com/mswiseman/mildewVision/tree/main/code/classification) and the May 1, 2025 mite damage training experiment.

## Download the classifier

From the repository root, run `python download_models.py --model vgg16`. This installs the [Zenodo v2 checkpoint](https://doi.org/10.5281/zenodo.24942094) in `leaf_damage/weights/VGG_model_ep048.tar` (1.6 GB). Do not extract it. For batch inference, run `python mitevision.py damage --input images --output results/damage` from the root. For the standalone scripts below, run `cd leaf_damage` first.

## Model performance

The existing VGG16 checkpoint **`VGG_model_ep048`** (training run [VGG_May01_05-37-33_2025](https://drive.google.com/drive/folders/1j1TDOzc_pnrFiZmaGc7LjP3S_jW6tjHo?usp=sharing)) was evaluated on 193 previously reserved image patches in `val.hdf5`. The original filenames were swapped in the training notebook: `test.hdf5` was used for model selection, and `val.hdf5` was used for the subsequent evaluation. All 193 evaluation patches were scored at the default softmax argmax decision rule. Download the [training and evaluation datasets](https://drive.google.com/drive/folders/1j1TDOzc_pnrFiZmaGc7LjP3S_jW6tjHo?usp=sharing).

| Metric | Result |
| --- | ---: |
| Accuracy | **97.93% (189/193)** |
| Balanced accuracy | 97.92% |
| Macro F1 | 0.9793 |
| ROC AUC | 0.9994 |
| Mite damage sensitivity (recall) | 95.83% |
| Healthy specificity | 100.00% |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Healthy (0) | 0.9604 | 1.0000 | 0.9798 | 97 |
| Mite damage (1) | 1.0000 | 0.9583 | 0.9787 | 96 |

![Epoch 48 confusion matrix and ROC curve](figures/confusion_roc.png)

*Rows of the confusion matrix represent true labels; columns are predictions. There were 97 true negatives, 92 true positives, four false negatives and zero false positives. The ROC legend rounds AUC to 1.00; the recorded AUC is 0.9994, not exactly 1.*

![Predicted probability distribution](figures/probability_distribution.png)

*Softmax damage scores for the 193 patches. The dashed line is the 0.5 decision boundary. These scores are not necessarily calibrated probabilities.*

![Random evaluation patches](figures/random_predictions.png)

*Example test patches with true and predicted classes and model confidence. See also [correctly detected damage](figures/true_positives.png), [correctly identified healthy tissue](figures/true_negatives.png) and [all four false negatives](figures/false_negatives.png).*

These are **recorded results from the supplied evaluation notebook**, not results from a new training run of this release. See [machine-readable metrics](figures/epoch048_metrics.json). The dataset's independence at the source-leaf level is not established. If multiple checkpoints were compared on the reserved assessment file, the selected checkpoint's performance is exploratory rather than a fully untouched test estimate.

## Saliency examples

The patch script compares Grad-CAM, guided backpropagation, Guided Grad-CAM and integrated gradients (Captum). The default attribution target is the damage logit (class 1), including on healthy patches; false negatives are additionally explained using the healthy logit (class 0).

![Patch saliency for correctly classified mite damage](figures/saliency_damage.png)

*Actual saved outputs for four correctly classified mite-damaged patches.*

![Damage-target saliency on false negatives](figures/saliency_false_negatives_damage.png)

*Damage-target maps for the four missed damage examples. Additional examples: [healthy patches](figures/saliency_healthy.png) and [healthy-target explanations for false negatives](figures/saliency_false_negatives_healthy.png).*

## Whole-leaf disk example

![Full leaf disk saliency and sliding-window predictions](figures/full_disk_saliency.png)

*Recorded full-disk example, `3-21-2025_4dpi_092-cascade_jpg.rf.718f3245b2c1d909dd3ffb03b7413d0f.jpg`. The six panels show the original image, blended patch-level damage scores, Grad-CAM, Guided Grad-CAM, a three-category classification map, and probability-weighted Guided Grad-CAM.*

| Setting / result | Value |
| --- | ---: |
| Original image dimensions | 8,254 × 5,502 px |
| Patch size | 448 × 448 px |
| Stride | 224 px (50% overlap) |
| Patches analyzed | 864 |
| Mean patch damage score | 36.43% |
| Patches with damage score ≥ 0.5 | 310 / 864 |

See the [recorded full-disk summary](figures/full_disk_example.json). Overlapping windows are blended with a floored Hann window, and saliency is normalized after stitching. The demonstration includes background (no leaf or focus mask). **Neither the mean score, positive-patch fraction nor saliency intensity is a measure of percentage leaf area damaged.** The three-category map uses exploratory thresholds of 0.2 and 0.8; these are not validated severity thresholds. Full-disk mapping requires matching spatial scale to the training patches.

## Quick start

Python 3.10+ and a compatible PyTorch/torchvision pair; a CUDA GPU is recommended, especially for VGG16 training and full-disk saliency. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Repository layout

```text
train.py                 # Self-contained training and basic assessment
evaluate.py             # Existing checkpoint evaluation + performance plots
saliency.py             # Four patch-level attribution methods
full_disk_saliency.py   # Sliding-window disk mapping
colab_examples.ipynb    # Run the analysis scripts from Google Colab
requirements.txt
figures/                # Recorded example PNGs and metrics JSON
```

The analysis scripts share model loading from `train.py` and `evaluate.py`; no external Blackbird or mildewVision checkout is needed. Weights, original HDF5 data and the full-resolution example JPEG are not included. The downloader installs the weights. Supply your own image or the datasets separately, for example:

```text
data/
  train.hdf5
  test.hdf5
  val.hdf5
  leaf_disk.jpg
weights/
  VGG_model_ep048.tar
```

Each HDF5 file must contain `images` (N,448,448,3; RGB uint8) and `labels` (N or N×1; numeric binary 0/1). The notebook's evaluation uses 0 = healthy and 1 = mite damage; verify this against the source annotations for any newly prepared dataset. Do not resize or change image scale silently. Keep patches from the same source leaf out of different splits for new experiments.

### 1. Train from scratch using the historical recipe

```bash
python train.py --data data
```

This initializes VGG16 from ImageNet V1 weights and fine-tunes all parameters. The first run downloads the pretrained weights. `--no-pretrained` is available for training without ImageNet initialization. Use `--batch-size 8` if GPU memory is insufficient (this changes the training recipe). The script selects CUDA, MPS or CPU automatically. The historical split assignments are the defaults (`test.hdf5` for model selection; `val.hdf5` for assessment). For new data with conventional filenames:

```bash
python train.py --data data --validation-file val.hdf5 --assessment-file test.hdf5
```

### 2. Evaluate the existing epoch 48 checkpoint

```bash
python evaluate.py --checkpoint weights/VGG_model_ep048.tar --dataset data/val.hdf5 --output results/evaluation
```

This runs full-precision inference on every patch, writes metrics JSON and predictions CSV, plots confusion matrix, ROC curve and score distributions, and saves random examples, confusion-category examples, uncertain cases and confident errors. For a newly trained model, pass `results/best.pt` instead. Use `--batch-size 4` for memory-constrained hardware. The original training script's basic evaluation option remains available:

```bash
python train.py --data data --evaluate weights/VGG_model_ep048.tar --output results/basic_evaluation
```

The extended evaluator is preferred for comparison with the recorded epoch 48 results because it follows the notebook's full-precision inference (the original training script uses CUDA autocast). Checkpoints may be dictionaries with `model_state_dict` or bare state dicts. Use trusted checkpoints; weights are loaded with `weights_only=True`. New checkpoint normalization overrides command-line fallback values.

### 3. Generate patch-level saliency maps

```bash
python saliency.py --checkpoint weights/VGG_model_ep048.tar --dataset data/val.hdf5 --output results/saliency
```

By default this selects four correctly classified patches per class and all errors (if present). Use `--n-healthy 2 --n-damaged 2 --skip-errors --ig-steps 16` for a smaller run. All four methods target logits; integrated gradients uses an all-zero normalized input (the training mean RGB baseline). Guided maps use absolute channel-mean gradient magnitude, and integrated gradients retains positive channel-summed contributions. Patch maps are independently normalized to their 99th percentile for display; these intensities are not comparable as absolute evidence across images. Normalized arrays are also saved as `.npz` files.

### 4. Map a full disk

```bash
python full_disk_saliency.py --checkpoint weights/VGG_model_ep048.tar --image data/leaf_disk.jpg --output results/full_disk --stride 224
```

The input is tiled without resizing; edge-aligned final windows and padding for small images provide coverage. `--stride 112` increases overlap and computational cost. The script writes a summary JSON, patch predictions CSV, six-panel visualization, full-resolution PNG maps and compressed raw/normalized arrays. Use `--figures-only` to skip the large full-resolution files while retaining the figure, CSV and summary. Several GB of available RAM can be needed for an 8k-pixel disk. Only the display figure is downsampled for memory efficiency. The current workflow intentionally does not apply a leaf mask.

### Google Colab

Open `colab_examples.ipynb` in [Colab](https://colab.research.google.com/), enable a GPU runtime, and edit the paths in the setup cell to point to the unzipped repository, original checkpoint, HDF5 evaluation file and example JPEG on Drive. The notebook runs the same three analysis scripts and displays saved plots inline. It does not retrain the model.

## Training configuration

| Parameter | Setting |
| --- | --- |
| Architecture | VGG16, two output logits, ImageNet V1 initialization |
| Training / selection / assessment | 1,542 / 193 / 193 patches |
| Optimizer | Adadelta (rho 0.9, eps 1e-6) |
| Learning rate / weight decay | 0.007569 / 0.041831 |
| Loss | Weighted cross-entropy (normalized inverse class frequencies) |
| Batch size | 32 |
| Max epochs / patience | 100 / 25 |
| LR scheduler | MultiStepLR: epochs 20 and 40, gamma 0.5 |
| Seed | 1701, per-epoch reseeding |
| RGB means | 0.5364, 0.6206, 0.4002 |
| RGB standard deviations | 0.1498, 0.1466, 0.1763 |

Augmentation: horizontal and vertical flips each with probability 0.5; rotation 0–180°, translation up to 5%, scale 0.9–1.1, brightness and contrast jitter 1.0–1.3. No resizing. CUDA mixed precision in training; CPU/MPS full precision. Training outputs include `best.pt`, `history.csv`, `config.json`, and `validation/` and `assessment/` metrics and predictions. Use `python train.py --help` or the corresponding analysis script's `--help` for options.

