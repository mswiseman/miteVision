#!/usr/bin/env bash

# -----------------------------
# Inference only: no GT metrics
# -----------------------------

time python inference_testing.py \
  --model_versions 211 \
  --output_dir ../test/output \
  --confidence_threshold 0.5 \
  --csv_file_name example_test.csv \
  --model_path ../models/detection_v211_4_class.pt \
  --base_dir ../test/5-11-2026_3dpi/1/

# -----------------------------
# Ground-truth evaluation
# -----------------------------

# time python inference_testing.py \
#   --model_versions 209 \
#   --output_dir ../test/output \
#   --confidence_threshold 0.5 \
#   --csv_file_name example_gt_test.csv \
#   --model_path ../models/detection_v209_5_class.pt \
#   --base_dir ../test/images \
#   --ground_truth \
#   --gt_label_dir ../test/labels \
#   --heatmap_performance
