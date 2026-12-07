"""Run both architectures on CPU without downloading weights."""
import subprocess
import sys
import tempfile
import csv
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from leaf_damage.train import model_init

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    for sub in ['images/a','images/b','masks/a','masks/b']:
        (d/sub).mkdir(parents=True)
    for sub in ['a','b']:
        Image.new('RGB',(480,448),'green').save(d/'images'/sub/'sample.jpg')
        Image.new('L',(480,448),255).save(d/'masks'/sub/'sample.jpg.png')
    detector = YOLO('yolo11n.yaml')
    detector.model = DetectionModel(detector.model.yaml, nc=3, verbose=False)
    detector.save(str(d/'test.pt'))
    torch.save(model_init(False).half().state_dict(),d/'test.tar')
    subprocess.run([sys.executable,str(root/'mitevision.py'),'analyze','--input','images',
                    '--output','run','--masks','masks','--weights','test.pt',
                    '--checkpoint','test.tar','--device','cpu'],cwd=d,check=True)
    with (d/'run/summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [r['Image_relative_path'] for r in rows] == ['a/sample.jpg','b/sample.jpg']
    for row in rows:
        assert row['Status'] == row['Damage_status'] == 'ok'
        assert row['Patches'] == '2'
        assert (d/row['Damage_map']).is_file() and (d/row['Output_image']).is_file()
