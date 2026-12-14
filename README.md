# miteVision

Count two-spotted spider mites by life stage and map feeding damage on leaf images. Run either model independently or combine results for images suitable for both models.

| Task | Model | Output | Reported performance |
|---|---|---|---|
| [Count mites](inference/README.md) | YOLO11 v210 | Counts by class and annotated images | 87.5% precision, 87.1% recall on 117 test images |
| [Classify damage](leaf_damage/README.md) | Binary VGG16 | Patch scores and maps | 97.93% accuracy on 193 held-out patches |

| Detection and missed detections | Full-disk saliency example |
|---|---|
| ![Detection example](assets/images/example_outputs.png) | ![Saliency example](leaf_damage/figures/full_disk_saliency.png) |

The examples above come from the advanced evaluation scripts. Batch maps show classifier scores. Patch accuracy does not establish accuracy for whole-leaf severity estimates.

## Quick start

Install Conda and Git, then run these commands in a terminal. The first run downloads packages and one detector. CPU inference is supported.

```bash
git clone https://github.com/mswiseman/miteVision.git
cd miteVision
conda env create -f environment.yml
conda activate mitevision
python download_models.py --model v210
python mitevision.py detect --input test/images --output results/example
```

Open **results/example/summary.csv** for counts and **results/example/detection/** for annotated images. Use a new output directory for each run.

## One Conda environment for both models

If you prefer to install manually, run the following from the repository root instead of creating the environment from YAML.

```bash
conda create -n mitevision -c conda-forge python=3.11 pip -y
conda activate mitevision
python -m pip install -r requirements.txt
python -m pip check
```

For later sessions, activate the environment and work from the repository root. [Tested packages](requirements-tested.txt) records the Python 3.11 macOS Apple Silicon environment. Use [requirements.txt](requirements.txt) for other platforms.

## Pretrained models

| Selection | Classes | Source |
|---|---|---|
| v210 (default) | Adult female, immature, viable egg | [Zenodo](https://zenodo.org/records/24942094) |
| v211 | v210 classes plus adult male | [Zenodo](https://zenodo.org/records/24942094) |
| v209 | v211 classes plus dead mite | [Zenodo](https://zenodo.org/records/24942094) |
| VGG16 | Healthy or damaged patch | [Zenodo](https://zenodo.org/records/24942094) |

Run one of these commands from the repository root. For combined analysis with the default detector, install v210 and VGG16.

```bash
python download_models.py --model vgg16  # Leaf damage only (1.6 GB)
python download_models.py --model v210   # Default detector (51 MB)
python download_models.py --all          # All four models (1.8 GB)
```

The downloader checks Zenodo’s MD5 before installing each file, reuses matching files and prints SHA-256. Detectors go in `models/` and VGG16 goes in `leaf_damage/weights/VGG_model_ep048.tar`. Leave the checkpoint intact. If you use `--output DIR`, pass the resulting file paths to `mitevision.py` with `--weights` for detection and `--checkpoint` for damage. See [model filenames](models/README.md).

## Batch analysis

Replace `images` with your folder of JPEG or PNG images. The commands search subfolders. Keep outputs and masks outside the image folder.

```bash
python mitevision.py detect --input images --model v210 --confidence 0.5 --output results/counts
python mitevision.py damage --input images --threshold 0.5 --output results/damage
python mitevision.py analyze --input images --model v210 --output results/both
```

Use combined mode only when the image scale and acquisition conditions suit both models. Each run writes `run.json` with parameters, software versions and checkpoint hashes. The summary joins records by relative path. Check status and error fields before analysis. Zero counts indicate a successful detection run with no predictions for that class. A failed image has missing measurements.

### Interpreting leaf damage

VGG16 scores 448 × 448 pixel windows at a default stride of 224 pixels. Small images use edge padding. The mean and percentage give equal weight to each retained window. **Positive_patches_pct** is the percentage scoring at or above the threshold. Overlapping windows and background can affect it. Do not interpret it as percent damaged leaf area.

Maps blend green (low) to red (high) over the original image using the mean score of overlapping windows. For attribution maps, HDF5 evaluation or training, see the [leaf damage guide](leaf_damage/README.md).

To exclude background-dominated windows, add `--masks masks --min-leaf 0.5`. For `images/trial/a.jpg`, provide `masks/trial/a.jpg.png` at the same dimensions, white for leaf and black for background. Values ≥128 count as leaf. Coverage uses original pixels only. The mask filters windows and clips the overlay. The classifier still sees the original patch. Missing masks and empty selections produce errors. Without masks, all windows count.

To estimate damage as a percentage of the full leaf area, supply these masks and use `--min-leaf 0`. This scores every window that touches the leaf. Each scored leaf pixel receives the mean score of the retained windows that cover it. The same `--threshold` applies to patch and stitched pixel scores.

For focused Blackbird images with one leaf against a low-texture background, use `--auto-mask` in place of `--masks`. The [mildewVision focus method](https://github.com/mswiseman/mildewVision/blob/main/code/analysis/leaf_mask.py) estimates the foreground from local image contrast and keeps the largest region. Automatic masking defaults to `--min-leaf 0` and saves the mask used for each image under `leaf_masks/`. Inspect the mask before using the area estimate, especially for blurry images, textured backgrounds, or leaves near the frame edge. If mask generation fails, the CSV records an error for that image.

With masks, the CSV reports leaf, scored-leaf, and flagged-leaf pixel counts and `Scored_leaf_area_pct`. `Estimated_leaf_damage_pct` divides flagged leaf pixels by all leaf pixels and is populated only when coverage is 100%. `Flagged_scored_leaf_area_pct` uses scored leaf pixels as the denominator so it remains interpretable with partial coverage. These are estimates from a patch classifier. Validate them against annotated damage masks before interpreting them as measured damage severity.

## Local interface

```bash
python -m pip install streamlit
python -m streamlit run app.py --server.address 127.0.0.1
```

Enter local paths, select a task and preview results or download the summary. Install the relevant weights first. Keep this interface local because it reads and writes files on the host.

## Reproducibility and citation

Run these checks from the repository root. The last test builds temporary random checkpoints and checks the complete CPU workflow without measuring biological accuracy.

```bash
python -m unittest discover -s inference
python -m unittest discover -s tests
python tests/smoke.py
```

Use [CITATION.cff](CITATION.cff) for software attribution and record your Git commit. Cite the [model weights, version 2](https://doi.org/10.5281/zenodo.24942094) and [extended test sets](https://doi.org/10.5281/zenodo.16945379) when applicable. See the [changelog](CHANGELOG.md) for changes.

## Study background and detector performance

Here, we present a high-throughput, semi-automated image analysis pipeline integrating the Blackbird CNC Microscopy Imaging Robot (available from [Moblanc Robotics](https://moblancrobotics.com/)) with computer vision models for mite life stage identification. We developed a [publicly available Roboflow hosted dataset](https://universe.roboflow.com/gent-lab/tssm-detection-v2/) of over 1,500 annotated images (nearly 32,000 labeled instances) spanning five biologically relevant classes across ten host species and >25 hop cultivars. Three YOLOv11-based object detection models (three-, four-, and five-class configurations) were trained with real and synthetic data and then evaluated on a diverse hold out set of real data. The three-class model achieved the highest overall performance on the hold out test set (precision = 0.875, recall = 0.871, mAP50 = 0.883), with detection accuracy robust to host background and moderate object densities. These contributions provide a foundation for semi-automated *in vitro* TSSM phenotyping and support the integration of image-based monitoring into TSSM management and resistance breeding programs.

![graphical abstract](assets/images/Figure4.jpg)


Training and evaluation logs for models v209, v210, and v211 can be found [here](v209_v210_v211_train_eval.ipynb).

Additional training data and model information are available on [Roboflow](https://universe.roboflow.com/gent-lab/). Performance metrics and specifications can be found below:

| Version | Type |  Details                                     | Stage | Images | Instances | Precision | Recall | mAP50 | mAP50-95 | #Classes | Classes                                                  |
|---------|---------|---------------------------------------------|-------|--------|-----------|-----------|--------|--------|-----------|----------|-----------------------------------------------------------|
| [v209](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/209) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Val | 118    | 1841      | 0.836     | 0.822  | 0.869  | 0.559     | 5        | Adult_female, Adult_male, Dead_mite, Immature, Viable_egg |
| [v209](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/209) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Test  | 117    | 2093      | 0.824     | 0.743  | 0.788  | 0.532     | 5        | Adult_female, Adult_male, Dead_mite, Immature, Viable_egg |
| [v210](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/210) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Val | 118    | 1683      | 0.892     | 0.925  | 0.939  | 0.597     | 3        | Adult_female, Immature, Viable_egg                        |
| [v210](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/210) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Test  | 117    | 1938      | 0.875     | 0.871  | 0.883  | 0.601     | 3        | Adult_female, Immature, Viable_egg                        |
| [v211](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/211) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Val | 118    | 1738      | 0.871     | 0.845  | 0.913  | 0.597     | 4        | Adult_female, Adult_male, Immature, Viable_egg            |
| [v211](https://universe.roboflow.com/gent-lab/tssm-detection-v2/model/211) | Object Detection  | With synthetic data, patience = 25, no pre-train augmentations | Test  | 115    | 1949      | 0.903     | 0.835  | 0.871  | 0.576     | 4        | Adult_female, Adult_male, Immature, Viable_egg            |
| [v118](https://universe.roboflow.com/gent-lab/tssm-detection-instance-segmentation/model/118) | Instance Segmentation | With synthetic data, patience = 25, no pre-train augmentations | Val |  40 | 639   |  0.898     |  0.892    |  0.927 |  0.704 |   4    | Adult_female, Adult_male, Immature, Viable_egg

## Data Visualization
Datasheets and R code used to create figures in our paper can be found in [`/datasheets`](datasheets) and [`/R_visualizations`](R_visualizations)

## Model Weights and Test Sets
To enable easier reproduction of our results, the referenced test sets and models in Wiseman et al. 2025 are also hosted separately [here](https://doi.org/10.5281/zenodo.16945379) and [here](https://doi.org/10.5281/zenodo.24942094), respectively.

## Custom Inference Evaluation
YOLOv11 comes with a built in validation function, but we wanted to extract more performance information about our models; thus, we mainly ran `jobs.sh` that called our custom inference testing script ([`/inference/inference_testing.py`](/inference/inference_testing.py)).

The `inference_testing.py` has a number of built-in extended ground truth validation metrics in addition to expanded arg-parse commands including:

- per-image performance metrics (IoU, recall, precision)
- ground truth and inference bounding boxes overlaid onto evaluated image (**A** below)
- missed detection mapping (**B** below)
- edge detection evaluation

![example of custom inference testing outputs](/assets/images/example_outputs.png)

## Contact
Michele Wiseman:
<michele.wiseman@oregonstate.edu>
