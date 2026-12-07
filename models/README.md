# Pretrained weights

Run `python download_models.py --all` from the repository root to install [Zenodo v2](https://doi.org/10.5281/zenodo.24942094). For a single model, use `python download_models.py --model NAME` with a name below.

| Name | Default path from the repository root |
| --- | --- |
| v209 | `models/detection_v209_5_class.pt` |
| v210 | `models/detection_v210_3_class.pt` |
| v211 | `models/detection_v211_4_class.pt` |
| vgg16 | `leaf_damage/weights/VGG_model_ep048.tar` |

If downloading manually, keep the files intact at these paths. Rerun the command to verify existing files. If verification fails, move the mismatched file aside before retrying.
