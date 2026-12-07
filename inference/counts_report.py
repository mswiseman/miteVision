"""Filesystem and CSV helpers for per-image mite counts (no ML dependencies)."""
import os
from pathlib import Path


def validate_directories(base_dir, output_dir):
    source = Path(base_dir).resolve()
    destination = Path(output_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"Input directory does not exist: {source}")
    if destination == source or destination in source.parents:
        raise ValueError("Output directory must not be the input directory or its parent.")


def iter_input_images(base_dir, output_dir):
    """Visit supported images in sorted order, excluding the output subtree."""
    destination = Path(output_dir).resolve()

    def raise_walk_error(error):
        raise error

    for root, dirs, files in os.walk(base_dir, onerror=raise_walk_error):
        dirs[:] = sorted(d for d in dirs if (Path(root) / d).resolve() != destination)
        for name in sorted(files):
            if not name.startswith('.') and name.lower().endswith(('.jpg', '.jpeg', '.png')):
                yield os.path.join(root, name)


def relative_image_path(image_path, base_dir):
    return Path(os.path.relpath(image_path, base_dir)).as_posix()


def model_class_names(names):
    """Get the model's class labels in class-ID order."""
    labels = [str(names[i]) for i in sorted(names, key=int)] if isinstance(names, dict) else [str(n) for n in names]
    if len(set(labels)) != len(labels) or set(labels) & set(wide_columns([])):
        raise ValueError("Model class names must be unique and not overlap report metadata.")
    return labels


def wide_columns(class_names):
    return ['Model_version', 'Image_name', 'Image_relative_path', 'Date_subdirectory', 'DPI',
            'Confidence_threshold', 'Status', 'Error', *class_names, 'Total_detections', 'Output_image']


def wide_row(class_names, *, model_version, image_path, base_dir, date_subdirectory,
             dpi_label, confidence_threshold, counts=None, output_image='', error=''):
    """Successful missing classes are zero; failed images have missing counts."""
    failed = counts is None
    if not failed and set(counts) - set(class_names):
        raise ValueError("Predicted class not present in loaded model class list.")
    row = {
        'Model_version': model_version,
        'Image_name': os.path.basename(image_path),
        'Image_relative_path': relative_image_path(image_path, base_dir),
        'Date_subdirectory': date_subdirectory,
        'DPI': dpi_label,
        'Confidence_threshold': confidence_threshold,
        'Status': 'error' if failed else 'ok',
        'Error': error if failed else '',
        'Output_image': '' if failed else output_image,
        'Total_detections': '' if failed else sum(counts.values()),
    }
    row.update({name: '' if failed else counts.get(name, 0) for name in class_names})
    return row
