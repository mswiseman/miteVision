"""Download and verify published miteVision detector weights."""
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


def digest(path, algorithm='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download(version, folder):
    name, expected = MODELS[version]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.exists():
        if digest(dest, 'md5') != expected:
            raise ValueError(f'Checksum mismatch. Move {dest} aside before retrying.')
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / name
            with urlopen(f'https://zenodo.org/records/16945337/files/{name}?download=1', timeout=90) as response, part.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if digest(part, 'md5') != expected:
                raise ValueError(f'Zenodo checksum mismatch for {name}')
            part.rename(dest)
    print(f'{dest} SHA-256 {digest(dest)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model', choices=MODELS)
    group.add_argument('--all', action='store_true', help='All three YOLO detectors')
    parser.add_argument('--output', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    for version in MODELS if args.all else [args.model]:
        download(version, args.output)
