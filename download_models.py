"""Download and verify published miteVision weights from Zenodo v2."""
import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODELS = {
    'v209': ('detection_v209_5_class.pt', 'd0c79f41fb7c274fc1426db64a7019a2'),
    'v210': ('detection_v210_3_class.pt', '2feb810c095d7f5ef67c346c57e7ce6f'),
    'v211': ('detection_v211_4_class.pt', '3faa04614608bf6fca8f5f7ee84af589'),
}


VGG = ('VGG_model_ep048.tar', '649b807597c32a60cbd5299a158bbb42')


def digest(path, algorithm='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download(version, folder=None):
    name, expected = VGG if version == 'vgg16' else MODELS[version]
    if folder is None:
        folder = ROOT / ('leaf_damage/weights' if version == 'vgg16' else 'models')
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.exists():
        if digest(dest, 'md5') != expected:
            raise ValueError(f'Checksum mismatch. Move {dest} aside before retrying.')
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / name
            print(f"Downloading {name} from Zenodo…", flush=True)
            with urlopen(f'https://zenodo.org/records/24942094/files/{name}?download=1', timeout=90) as response, part.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if digest(part, 'md5') != expected:
                raise ValueError(f'Zenodo checksum mismatch for {name}')
            part.rename(dest)
    print(f'{dest} SHA-256 {digest(dest)}')


def main(argv=None):
    choices = (*MODELS, 'vgg16')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model', choices=choices)
    group.add_argument('--all', action='store_true', help='All four models (1.8 GB)')
    parser.add_argument('--output', type=Path, help='Place all selected files in this directory')
    args = parser.parse_args(argv)
    for version in choices if args.all else [args.model]:
        download(version, args.output)


if __name__ == '__main__':
    main()
