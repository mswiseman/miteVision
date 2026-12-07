# Changelog

## Unreleased

- Zenodo v2 supplies all four weights. Use `--model vgg16` for leaf damage. The `--all` download now includes the 1.6 GB classifier.

- Added batch detection, damage scoring and combined reports with optional leaf masks.
- Added a local Streamlit interface, verified detector downloads and run metadata.
- Added a Conda environment, tested package snapshot and automated checks.
- The advanced detector requires one explicit version per checkpoint. Published versions must match the expected class count.
