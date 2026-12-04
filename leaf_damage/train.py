#!/usr/bin/env python3
"""Mite damage binary patch classification, adapted from mswiseman/mildewVision
(code/classification/{run,solver,dataloader,utils,inference}.py) and the May 2025 notebook.
"""
import argparse
import csv
import json
from pathlib import Path
import random

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

MEAN = [0.5364, 0.6206, 0.4002]
STD = [0.1498, 0.1466, 0.1763]


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(n)


class PatchDataset(Dataset):
    def __init__(self, path, transform):
        self.path, self.transform = str(path), transform
        self.handle = None
        with h5py.File(path, 'r') as f:
            raw = f['labels'][:]
            if not np.isin(raw, [0, 1]).all():
                raise ValueError(f'{path}: labels must be 0 or 1')
            self.labels = raw.reshape(-1).astype(np.int64)
            x = f['images']
            if x.ndim != 4 or x.shape[1:] != (448, 448, 3) or x.dtype != np.uint8 or len(x) != len(self.labels) or not len(x):
                raise ValueError(f'{path}: expected nonempty uint8 images (N,448,448,3) and N binary labels')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.handle is None:
            self.handle = h5py.File(self.path, 'r')
        return self.transform(self.handle['images'][i]), int(self.labels[i])


def transforms(mean, std, train=False):
    ops = [T.ToPILImage()]
    if train:
        ops += [T.RandomHorizontalFlip(p=0.5), T.RandomVerticalFlip(p=0.5),
                T.RandomAffine(degrees=(0,180), translate=(0.05,0.05), scale=(0.9,1.1)),
                T.ColorJitter(brightness=(1.0,1.3), contrast=(1.0,1.3))]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(mean, std)])


def model_init(pretrained):
    m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2, bias=True)
    return m


def loader(path, a, train=False):
    ds = PatchDataset(path, transforms(a.means, a.stds, train))
    return DataLoader(ds, batch_size=a.batch_size, shuffle=train, num_workers=a.workers,
                      drop_last=train, pin_memory=a.device.startswith('cuda'),
                      persistent_workers=a.workers > 0)


def epoch(model, dl, device, criterion=None, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0., 0
    ys, ps = [], []
    with torch.set_grad_enabled(training):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(x)
                loss = criterion(logits, y) if criterion is not None else None
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            if loss is not None:
                total_loss += loss.item()*len(y)
            n += len(y)
            ys.extend(y.cpu().tolist())
            ps.extend(logits.detach().float().softmax(1).cpu().numpy().tolist())
    if not n:
        raise ValueError('No batches processed; reduce batch size.')
    y, p = np.asarray(ys), np.asarray(ps)
    pred = p.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    m = dict(n=n, accuracy=float((y==pred).mean()), macro_f1=float(f1.mean()),
             macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
             class_1_f1=float(f1[1]), class_1_precision=float(precision[1]), class_1_recall=float(recall[1]),
             confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),
             support=support.tolist(), roc_auc=float(roc_auc_score(y,p[:,1])) if len(np.unique(y))==2 else None)
    if criterion is not None:
        m['loss'] = total_loss/n
    return m, y, p


def assess(model, dl, device, output):
    m,y,p = epoch(model,dl,device)
    output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
    with (output/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['index','true_label','predicted_label','probability_0','probability_1'])
        for i,(label,prob) in enumerate(zip(y,p)):
            w.writerow([i,label,prob.argmax(),*prob])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(np.array(m['confusion_matrix']),display_labels=['0','1']).plot(cmap='Blues')
    plt.savefig(output/'confusion_matrix.png',dpi=200,bbox_inches='tight'); plt.close()
    print(json.dumps(m,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--train-file',default='train.hdf5')
    p.add_argument('--validation-file',default='test.hdf5',help='Original notebook used test.hdf5 for model selection')
    p.add_argument('--assessment-file',default='val.hdf5')
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--evaluate',type=Path,help='Existing VGG checkpoint; skip training')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=25)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=0.007569)
    p.add_argument('--weight-decay',type=float,default=0.041831)
    p.add_argument('--means',type=float,nargs=3,default=MEAN)
    p.add_argument('--stds',type=float,nargs=3,default=STD)
    p.add_argument('--seed',type=int,default=1701)
    p.add_argument('--select-by',choices=['macro_f1','accuracy'],default='macro_f1')
    p.add_argument('--device',default='auto')
    p.add_argument('--no-pretrained',action='store_true')
    a=p.parse_args()
    if a.device=='auto':
        a.device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device=torch.device(a.device)
    seed(a.seed)
    if min(a.stds)<=0 or min(a.epochs,a.patience,a.batch_size)<1 or a.workers<0:
        p.error('Invalid training parameters')
    a.output.mkdir(parents=True,exist_ok=True)
    paths=[(a.data/name).resolve() for name in (a.train_file,a.validation_file,a.assessment_file)]
    if not a.evaluate and len(set(paths))!=3:
        p.error('Training, selection and assessment must use distinct files')
    if a.evaluate:
        ck=torch.load(a.evaluate,map_location='cpu',weights_only=True)
        if 'normalization' in ck:
            a.means,a.stds=ck['normalization']['means'],ck['normalization']['stds']
        model=model_init(False)
        model.load_state_dict(ck.get('model_state_dict',ck))
        assess(model.to(device),loader(paths[2],a),device,a.output/'assessment')
        return
    train,valid,test=[loader(path,a,i==0) for i,path in enumerate(paths)]
    counts=np.bincount(train.dataset.labels,minlength=2).astype(np.float32)
    if np.any(counts==0):
        p.error('Both classes must occur in training data')
    inv=counts.sum()/(counts+1e-8)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(inv/inv.mean(),device=device))
    model=model_init(not a.no_pretrained).to(device)
    optimizer=torch.optim.Adadelta(model.parameters(),lr=a.lr,weight_decay=a.weight_decay,rho=0.9,eps=1e-6)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[20,40],gamma=0.5)
    scaler=torch.amp.GradScaler('cuda') if device.type=='cuda' else None
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str,indent=2)+'\n')
    best=-float('inf'); stale=0
    with (a.output/'history.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','lr','train_loss','train_accuracy','val_loss','val_accuracy','val_macro_f1'])
        for ep in range(1,a.epochs+1):
            seed(a.seed+ep)
            tr,_,_=epoch(model,train,device,criterion,optimizer,scaler)
            va,_,_=epoch(model,valid,device,criterion)
            w.writerow([ep,optimizer.param_groups[0]['lr'],tr['loss'],tr['accuracy'],va['loss'],va['accuracy'],va['macro_f1']]); f.flush()
            print(f"Epoch {ep}: train accuracy={tr['accuracy']:.4f} val accuracy={va['accuracy']:.4f} val macro F1={va['macro_f1']:.4f}",flush=True)
            scheduler.step()
            if va[a.select_by]>best:
                best=va[a.select_by]; stale=0
                torch.save(dict(epoch=ep,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),normalization=dict(means=a.means,stds=a.stds),validation=va),a.output/'best.pt')
            else:
                stale+=1
                if stale>=a.patience: break
    ck=torch.load(a.output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model_state_dict']); del ck
    assess(model,valid,device,a.output/'validation')
    assess(model,test,device,a.output/'assessment')


if __name__=='__main__':
    main()
