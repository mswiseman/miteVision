# Inference Tutorial

This folder contains tools for running YOLO-based object detection inference on mite images and, optionally, evaluating model predictions against YOLO-format ground-truth labels.

The main files are:

* [`inference_testing.py`](inference_testing.py): runs inference, saves annotated images, and writes both long- and wide-format CSV summaries.
* [`jobs.sh`](jobs.sh): provides example commands for running one or more inference jobs.

![Example inference outputs](/assets/images/example_outputs.png)

**Example outputs from `inference_testing.py`.**
(A) Predicted and ground-truth bounding boxes overlaid on the original image.
(B) Missed-detection map showing where ground-truth objects were not detected by the model.

---

## What this script does

`inference_testing.py` can be used in two modes:

1. **Inference only**
   Use this when you want to run a trained YOLO model on a folder of images and save prediction outputs.

2. **Ground-truth evaluation**
   Use this when you have YOLO-format label files and want to calculate performance metrics such as precision, recall, average IoU, and missed detections.

In both modes, the script searches recursively through the image folder, so nested folders are allowed. The wide-format CSV includes every attempted image, including images with zero detections. Input subdirectories are mirrored in the output directory to keep repeated filenames separate.

---

## Requirements

Recommended Python versions:

```text
Python 3.9–3.11
```

A GPU with CUDA is recommended for faster inference, but CPU inference should also work for smaller datasets.

Required Python packages:

```text
# PyTorch framework
torch>=2.1,<3
torchvision>=0.16

# YOLOv11 / Ultralytics
ultralytics>=8.3.4

# Image and vision utilities
supervision>=0.20.0
pillow>=9.1.0
opencv-python>=4.8.0
numpy>=1.24

# Plotting and statistics
matplotlib>=3.7
scipy>=1.10
```

---

## YOLO label format

Ground-truth labels should be stored as YOLO-format `.txt` files.

Each row should follow this format:

```text
class_id x_center y_center width height
```

Example:

```text
0 0.512 0.447 0.031 0.028
```

Important notes:

* Values should be normalized from 0 to 1.
* Each row represents one labeled object.
* The label filename must match the image filename, except for the extension.

---

## Quick start

From the `inference/` folder, run the example job script:

```bash
bash jobs.sh
```

Or run a single inference command directly:

```bash
time python inference_testing.py \
  --model_versions 211 \
  --output_dir "C:/Users/blackbird_user/Desktop/miteVision/test/output" \
  --confidence_threshold 0.5 \
  --csv_file_name example_test.csv \
  --model_path "C:/Users/blackbird_user/Desktop/miteVision/models/detection_v211_4_class.pt" \
  --base_dir "C:/Users/blackbird_user/Desktop/miteVision/test/images/5-11-2026_3dpi/1"
```

This command will:

* Load the YOLO model from `--model_path`
* Find all `.jpg`, `.jpeg`, and `.png` images in `--base_dir`
* Run object detection on each image
* Save annotated output images to `--output_dir`
* Save the original long-format CSV `example_test.csv` and the per-image counts CSV `example_test_wide.csv`

---

## Running inference only

Use this mode when you only want model predictions, boxed output images, and CSV summaries.

```bash
time python inference_testing.py \
  --model_versions 211 \
  --output_dir "C:/Users/blackbird_user/Desktop/miteVision/test/output" \
  --confidence_threshold 0.5 \
  --csv_file_name example_test.csv \
  --model_path "C:/Users/blackbird_user/Desktop/miteVision/models/detection_v211_4_class.pt" \
  --base_dir "C:/Users/blackbird_user/Desktop/miteVision/test/images/5-11-2026_3dpi/1"
```

This mode does **not** require labels.

The `output_v*.jpg` files are the annotated images with model-predicted bounding boxes.

---

## Batch inference and per-image counts

For the three-class v210 model, from the repository root:

```bash
python inference/inference_testing.py --model_versions 210 --model_path models/detection_v210_3_class.pt --base_dir input_images --output_dir results --confidence_threshold 0.5 --csv_file_name mite_counts.csv
```

This produces both:

* `results/mite_counts.csv` — the original long-format table (one row per detected or ground-truth class per image). The existing columns are retained, with `Image_relative_path` appended.
* `results/mite_counts_wide.csv` — one row per attempted image per model version, with one column for each class in the loaded checkpoint and a `Total_detections` column. No labels are required.

Illustrative wide-format output (metadata columns omitted):

| Image_relative_path | Adult_female | Immature | Viable_egg | Total_detections | Status | Error |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| rep1/leaf_001.jpg | 5 | 12 | 48 | 65 | ok | |
| rep2/leaf_001.jpg | 0 | 0 | 15 | 15 | ok | |
| rep2/leaf_002.jpg | 0 | 0 | 0 | 0 | ok | |
| rep2/unreadable.jpg | | | | | error | OSError: ... |

The full table also includes model version, basename, date, DPI, confidence threshold and the annotated output path. The class columns are derived from the actual model, so v209 and v211 include their additional classes without any configuration changes. A class absent from the model is **not** a class with a zero count.

* Successful images with no detections have explicit numeric zeros.
* Failed image processing (e.g., an unreadable file or prediction failure) is recorded with `Status=error`, blank count fields and an error message. Other images are still processed; the command exits with status 1 at the end if any image failed. Filter to `Status=ok` before analyzing counts. A failure to load the model or write the reports is a run-level error.
* Relative paths use forward slashes. Padded and annotated images are saved in matching subdirectories under `--output_dir`. The output directory can be outside or inside the input directory; if nested, it is excluded from recursive input discovery. It must not be the input directory itself or one of its ancestors.
* Both CSVs and matching generated images are overwritten when rerunning with the same names and output directory. Use separate output directories for different runs or models to retain previous results. Supply one actual model weights file per invocation (`--model_versions` is an output identifier, not a weight selector).

## Running ground-truth evaluation

Use this mode when you want to compare model predictions against human-labeled ground truth.

```bash
time python inference_testing.py \
  --model_versions 209 \
  --output_dir "C:/Users/blackbird_user/Desktop/miteVision/test/output" \
  --confidence_threshold 0.5 \
  --csv_file_name example_gt_test.csv \
  --model_path "C:/Users/blackbird_user/Desktop/miteVision/models/detection_v209_5_class.pt" \
  --base_dir "C:/Users/blackbird_user/Desktop/miteVision/test/images" \
  --ground_truth \
  --gt_label_dir "C:/Users/blackbird_user/Desktop/miteVision/test/labels" \
  --heatmap_performance
```

This command will run inference and compare the predictions to YOLO-format labels.

---

## Important arguments

| Argument                 |                           Required? | Description                                                                                      |
| ------------------------ | ----------------------------------: | ------------------------------------------------------------------------------------------------ |
| `--model_versions`       |                                  No | Version number written into output filenames and CSV rows. Useful when comparing several models. |
| `--output_dir`           |                                 Yes | Folder where CSVs, resized images, annotated images, and evaluation outputs are saved.           |
| `--confidence_threshold` |                                  No | Minimum confidence score required to keep a detection. Default is `0.5`.                         |
| `--csv_file_name`        |                                  No | Name of the long-format results CSV. Default is `results.csv`; the wide report is automatically named `results_wide.csv`.                                               |
| `--model_path`           |                                 Yes | Path to the trained YOLO `.pt` model file.                                                       |
| `--base_dir`             |                                 Yes | Folder containing images to process. The script searches recursively.                            |
| `--ground_truth`         |                                  No | Enables comparison against YOLO-format labels.                                                   |
| `--gt_label_dir`         | Required only with `--ground_truth` | Folder containing YOLO-format `.txt` label files.                                                |
| `--heatmap_performance`  |                                  No | Saves missed-detection heatmap outputs. Only useful with `--ground_truth`.                       |

---

## Output files

Both CSVs are saved in the folder specified by `--output_dir`. Generated images preserve the relative input subdirectory structure.

| File type                  | Description                                                                                                |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `*.csv`                    | Original long-format summary of detections and, if enabled, ground-truth evaluation metrics.                |
| `*_wide.csv`               | Zero-inclusive per-image class counts, total count, relative input path, status and error information.       |
| `padded_*.jpg`             | Resized and padded image used internally for inference.                                                    |
| `output_v*_full.jpg`       | Annotated image showing model predictions. If `--ground_truth` is used, ground-truth boxes are also shown. |
| `missed_detections_v*.png` | Visualization of missed ground-truth boxes. Only created with `--heatmap_performance`.                     |
| `missed_boxes_v*.pkl`      | Pickled dictionary containing missed boxes by class. Only created with `--heatmap_performance`.            |

---

## Date and DPI extraction

The script can automatically extract date and DPI information from folder names formatted like this:

```text
5-11-2026_3dpi
```

For example:

```text
test/
  images/
    5-11-2026_3dpi/
      1/
        009-Early_Choice.jpg
        011-onager_007_rep1.jpg
```

This will produce CSV values similar to:

```text
Date_subdirectory = 5-11-2026
DPI = 3dpi
```

If the image path does not contain a folder matching this pattern, the CSV may show:

```text
Date_subdirectory = Unknown
DPI =
```

---

## Windows Git Bash notes

When running from Git Bash on Windows, use forward slashes in file paths:

```text
C:/Users/blackbird_user/Desktop/miteVision/test/output
```

Avoid backslashes:

```text
C:\Users\blackbird_user\Desktop\miteVision\test\output
```

Forward slashes help prevent shell path parsing errors.

---

## Running several models in parallel

Inference usually runs quickly, but you can parallelize jobs if your computer has enough CPU, RAM, and GPU memory.

The example below runs up to three jobs at the same time.

```bash
# Maximum number of concurrent jobs
MAX_JOBS=3

# Commands to run
commands=(
"time python inference_testing.py --model_versions 209 --output_dir /output/ --confidence_threshold 0.5 --csv_file_name example.csv --base_dir /test/model_209/images/ --model_path /models/detection_v209_5_class.pt --ground_truth --gt_label_dir /test/model_209/labels/"
"time python inference_testing.py --model_versions 210 --output_dir /output/ --confidence_threshold 0.5 --csv_file_name example.csv --base_dir /test/model_210/images/ --model_path /models/detection_v210_3_class.pt --ground_truth --gt_label_dir /test/model_210/labels/"
"time python inference_testing.py --model_versions 211 --output_dir /output/ --confidence_threshold 0.5 --csv_file_name example.csv --base_dir /test/model_211/images/ --model_path /models/detection_v211_4_class.pt --ground_truth --gt_label_dir /test/model_211/labels/"
)

# Wait until a job slot is available
wait_for_free_job_slot() {
    while : ; do
        jobs_running=$(jobs -r | wc -l)
        if [[ $jobs_running -lt $MAX_JOBS ]]; then
            break
        fi
        sleep 1
    done
}

# Run each command in the background
for cmd in "${commands[@]}"; do
    eval "$cmd" &
    wait_for_free_job_slot
done

# Wait for all jobs to finish
wait
```

Use a smaller `MAX_JOBS` value if your computer slows down, runs out of memory, or the GPU becomes overloaded.

---

## Troubleshooting

### Date or DPI says `Unknown`

The image path probably does not contain a folder formatted like this:

```text
5-11-2026_3dpi
```

To debug, temporarily print the paths Python is seeing:

```python
print("ABS base_dir:", os.path.abspath(base_dir))
print("ABS image_path:", os.path.abspath(image_path))
```

The absolute image path should include the date/DPI folder.

---

### `KeyError: 4`

This usually means the model predicted class ID `4`, but the loaded model class dictionary does not contain a class with ID `4`.

To debug, print:

```python
print(model.names)
print("predicted class ids:", cls_ids)
```

Make sure the model file matches the expected number of classes.

For example:

```text
detection_v211_4_class.pt
```

should be used for a 4-class model, while:

```text
detection_v209_5_class.pt
```

should be used for a 5-class model.

---

### No ground-truth metrics appear in the CSV

Make sure your command includes:

```bash
--ground_truth
```

Also make sure `--gt_label_dir` points to the folder containing the YOLO-format `.txt` files.

The label files should match the image filenames:

```text
images/009-Early_Choice.jpg
labels/009-Early_Choice.txt
```

---

### Output images are created but not listed in the CSV

Make sure the script writes an `Output_image` column and stores the annotated image path for each row.

---

### No images are processed

Check that `--base_dir` points to the folder containing your images.

The script looks for:

```text
.jpg
.jpeg
.png
```

Also remember that the search is recursive, so `--base_dir` can point to a parent folder containing several image subfolders.

---

## Suggested workflow

For a new model, a good workflow is:

1. Run inference on a small folder of images.
2. Check the annotated output images.
3. Adjust `--confidence_threshold` if needed.
4. Run ground-truth evaluation on a labeled test set.
5. Compare the CSV metrics and missed-detection maps across model versions.

This makes it easier to catch path issues, class mismatches, or poor confidence-threshold settings before running a large batch.

## Reporting regression tests

From the repository root, run the standard-library tests (no model download or ML packages required):

```bash
python -m unittest discover -s inference -p 'test_counts_report.py'
```

