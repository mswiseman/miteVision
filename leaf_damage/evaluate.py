#!/usr/bin/env python3
"""Evaluate the binary VGG16 mite classifier and visualize held-out patches.
Derived from the evaluation cells of the updated mite-damage notebook.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from sklearn.metrics import (classification_report, accuracy_score,
    balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay)
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import PatchDataset, model_init, MEAN, STD

CLASS_NAMES = ['Healthy', 'Mite damage']


def add_model_args(parser):
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='auto', help='auto, cuda, cuda:0, mps, cpu')
    parser.add_argument('--means', type=float, nargs=3, default=MEAN)
    parser.add_argument('--stds', type=float, nargs=3, default=STD)
    return parser


def load_model(checkpoint, device='auto', means=MEAN, stds=STD):
    """Load legacy or release state dict, without downloading pretrained weights."""
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device = torch.device(device)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    norm = ck.get('normalization', {})
    means, stds = norm.get('means', means), norm.get('stds', stds)
    if len(means) != 3 or len(stds) != 3 or min(stds) <= 0:
        raise ValueError('Expected three RGB means and positive standard deviations')
    model = model_init(False)
    model.load_state_dict(ck.get('model_state_dict', ck))
    model.to(device).eval()
    transform = T.Compose([T.ToTensor(), T.Normalize(means, stds)])
    print(f'Device: {device}; checkpoint: {checkpoint}; RGB mean={means}, std={stds}')
    return model, transform, device


def predict_dataset(model, transform, device, dataset, batch_size=16):
    """Full precision, all samples, original HDF5 ordering."""
    ds = PatchDataset(dataset, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities = []
    try:
        with torch.inference_mode():
            for x, _ in tqdm(loader, desc='Evaluating patches'):
                probabilities.append(model(x.to(device)).softmax(1).cpu().numpy())
    finally:
        if ds.handle is not None:
            ds.handle.close()
    return ds.labels.copy(), np.concatenate(probabilities)


def groups(y, pred):
    return {'true_positives': np.flatnonzero((y == 1) & (pred == 1)),
            'true_negatives': np.flatnonzero((y == 0) & (pred == 0)),
            'false_positives': np.flatnonzero((y == 0) & (pred == 1)),
            'false_negatives': np.flatnonzero((y == 1) & (pred == 0))}


def save_figure(fig, path):
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def show_predictions(dataset, y, p, indices, title, path, cols=4):
    if not len(indices):
        print(f'{title}: no matching images')
        return
    pred = p.argmax(1)
    fig, axes = plt.subplots(int(np.ceil(len(indices)/cols)), cols,
        figsize=(cols*3.5, 3.8*int(np.ceil(len(indices)/cols))), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    with h5py.File(dataset, 'r') as f:
        for ax, i in zip(axes.flat, indices):
            i = int(i)
            ax.imshow(f['images'][i])
            ax.set_title(f'Image {i}\nTrue: {CLASS_NAMES[y[i]]}\nPred: {CLASS_NAMES[pred[i]]} ({p[i].max():.1%})',
                color='forestgreen' if y[i] == pred[i] else 'red', fontsize=11)
    fig.suptitle(title, fontsize=18, fontweight='bold')
    fig.tight_layout()
    save_figure(fig, path)


def evaluate(dataset, y, p, output, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    both = len(np.unique(y)) == 2
    report = classification_report(y, pred, labels=[0,1], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    metrics = {'n': len(y), 'accuracy': accuracy_score(y,pred),
        'balanced_accuracy': balanced_accuracy_score(y,pred),
        'macro_f1': f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),
        'roc_auc': roc_auc_score(y,p[:,1]) if both else None,
        'confusion_matrix': cm.tolist(), 'class_names': CLASS_NAMES,
        'classification_report': report}
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics, indent=2))
    with (output/'predictions.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id','true_label','predicted_label','healthy_probability','damage_probability','confidence','correct'])
        for i in range(len(y)):
            w.writerow([i,y[i],pred[i],*p[i],p[i].max(),y[i]==pred[i]])
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap='Blues', ax=axes[0], colorbar=False)
    axes[0].set_title('Mite Damage — Confusion Matrix')
    if both:
        RocCurveDisplay.from_predictions(y,p[:,1],name='VGG16',ax=axes[1])
        axes[1].plot([0,1],[0,1],'--',color='gray')
        axes[1].set_title('Receiver Operating Characteristic')
    else:
        axes[1].text(.5,.5,'ROC requires both classes',ha='center'); axes[1].axis('off')
    fig.tight_layout(); save_figure(fig, output/'confusion_roc.png')
    fig,ax=plt.subplots(figsize=(10,5)); bins=np.linspace(0,1,26)
    for i,color in enumerate(['forestgreen','darkorange']):
        ax.hist(p[y==i,1],bins=bins,alpha=.65,color=color,label=CLASS_NAMES[i])
    ax.axvline(.5,color='black',ls='--',label='Classification threshold')
    ax.set(xlabel='Predicted probability of mite damage',ylabel='Number of images',title='Distribution of model predictions')
    ax.legend(); fig.tight_layout(); save_figure(fig,output/'probability_distribution.png')
    rng=np.random.default_rng(seed)
    def sample(ids,n): return rng.choice(ids,min(n,len(ids)),replace=False)
    show_predictions(dataset,y,p,sample(np.arange(len(y)),16),'Random evaluation images',output/'random_predictions.png')
    for name,ids in groups(y,pred).items():
        show_predictions(dataset,y,p,sample(ids,8),name.replace('_',' ').title(),output/(name+'.png'))
    show_predictions(dataset,y,p,np.argsort(abs(p[:,1]-.5))[:12],'Most uncertain predictions',output/'uncertain.png')
    bad=np.flatnonzero(y!=pred); bad=bad[np.argsort(p[bad].max(1))[::-1]]
    show_predictions(dataset,y,p,bad[:12],'Most confidently incorrect predictions',output/'confident_errors.png')
    return metrics


def main():
    parser=add_model_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--dataset',type=Path,required=True,help='HDF5 assessment file (historically val.hdf5)')
    parser.add_argument('--output',type=Path,default=Path('results/evaluation'))
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args()
    if a.batch_size<1: parser.error('batch size must be positive')
    m,t,d=load_model(a.checkpoint,a.device,a.means,a.stds)
    y,p=predict_dataset(m,t,d,a.dataset,a.batch_size)
    evaluate(a.dataset,y,p,a.output,a.seed)

if __name__=='__main__':
    main()
