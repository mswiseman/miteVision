#!/usr/bin/env python3
"""Patch-level saliency (Captum), adapted from the executed Colab example."""
import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm
from evaluate import add_model_args, load_model, predict_dataset, groups, CLASS_NAMES, plt


def init_saliency(model):
    from captum.attr import LayerGradCam, GuidedBackprop, GuidedGradCam, IntegratedGradients
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    layer = [m for m in model.features if isinstance(m, nn.Conv2d)][-1]
    return (LayerGradCam(model, layer), GuidedBackprop(model),
            GuidedGradCam(model, layer), IntegratedGradients(model))


def normalize_map(array, percentile=99):
    array = np.maximum(array, 0)
    upper = np.percentile(array, percentile)
    if upper <= 0:
        upper = array.max()
    return np.clip(array / max(upper, 1e-12), 0, 1)


def overlay(image, heatmap, alpha=.65, cmap='inferno'):
    """Explicit RGB blend, avoiding backend-dependent stacked image alpha."""
    color = plt.get_cmap(cmap)(heatmap, bytes=True)[..., :3]
    a = (alpha * heatmap)[..., None]
    return np.rint(image * (1-a) + color * a).astype(np.uint8)


def generate_saliency(image, model, transform, device, methods, target=1, steps=32):
    from captum.attr import LayerAttribution
    gradcam, gbp, ggc, ig = methods
    x = transform(image.copy()).unsqueeze(0).to(device).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        cam = gradcam.attribute(x, target=target, relu_attributions=True)
        cam = LayerAttribution.interpolate(cam, x.shape[-2:], interpolate_mode='bilinear')
        bp = gbp.attribute(x, target=target)
        guided = ggc.attribute(x, target=target, interpolate_mode='bilinear')
        integrated = ig.attribute(x, baselines=torch.zeros_like(x), target=target,
                                  n_steps=steps, internal_batch_size=2)
    raw = {'Grad-CAM': cam.squeeze(), 'Guided Backprop': bp.abs().mean(1).squeeze(),
           'Guided Grad-CAM': guided.abs().mean(1).squeeze(),
           'Integrated Gradients': integrated.sum(1).clamp(min=0).squeeze()}
    return {k: v.detach().cpu().numpy() for k,v in raw.items()}


def render_group(dataset, ids, title, output, filename, target, y, p,
                 model, transform, device, methods, steps, percentile, alpha):
    if not len(ids):
        print(f'{title}: no matching images'); return
    fig, axes = plt.subplots(len(ids), 5, figsize=(18,3.7*len(ids)), squeeze=False)
    with h5py.File(dataset,'r') as f:
        for row,idx in enumerate(tqdm(ids,desc=title)):
            idx=int(idx); img=f['images'][idx]; pred=int(p[idx].argmax())
            raw=generate_saliency(img,model,transform,device,methods,target,steps)
            maps={k:normalize_map(v,percentile) for k,v in raw.items()}
            axes[row,0].imshow(img)
            axes[row,0].set_title(f'Image {idx}\nTrue: {CLASS_NAMES[y[idx]]}\nPred: {CLASS_NAMES[pred]}\nP(damage): {p[idx,1]:.1%}',
                                  color='forestgreen' if y[idx]==pred else 'red',fontsize=11)
            for col,(name,heat) in enumerate(maps.items(),1):
                axes[row,col].imshow(overlay(img,heat,alpha))
                axes[row,col].set_title(name,fontsize=12,fontweight='bold')
            for ax in axes[row]: ax.axis('off')
            np.savez_compressed(output/f'image_{idx}_target_{target}.npz',
                **{k.lower().replace(' ','_').replace('-','_'): v for k,v in maps.items()})
    fig.suptitle(f'{title}\nAttribution target: {CLASS_NAMES[target]}',fontsize=18,fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.95]); fig.savefig(output/filename,dpi=200,bbox_inches='tight',facecolor='white'); plt.close(fig)


def main():
    parser=add_model_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('results/saliency'))
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--n-healthy',type=int,default=4)
    parser.add_argument('--n-damaged',type=int,default=4)
    parser.add_argument('--skip-errors',action='store_true')
    parser.add_argument('--ig-steps',type=int,default=32)
    parser.add_argument('--percentile',type=float,default=99)
    parser.add_argument('--alpha',type=float,default=.65)
    parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args()
    if min(a.n_healthy,a.n_damaged)<0 or min(a.batch_size,a.ig_steps)<1 or not 0<a.percentile<=100 or not 0<=a.alpha<=1:
        parser.error('Invalid visualization parameters')
    a.output.mkdir(parents=True,exist_ok=True)
    model,transform,device=load_model(a.checkpoint,a.device,a.means,a.stds)
    y,p=predict_dataset(model,transform,device,a.dataset,a.batch_size)
    g=groups(y,p.argmax(1)); rng=np.random.default_rng(a.seed)
    def sample(ids,n): return rng.choice(ids,min(n,len(ids)),replace=False)
    jobs=[(sample(g['true_positives'],a.n_damaged),'Correctly classified mite damage','01_true_positives.png',1),
          (sample(g['true_negatives'],a.n_healthy),'Correctly classified healthy tissue','02_true_negatives.png',1)]
    if not a.skip_errors:
        jobs += [(g['false_positives'],'False positives — predicted damage','03_false_positives.png',1),
                 (g['false_negatives'],'False negatives — missed mite damage','04_false_negatives_damage_target.png',1),
                 (g['false_negatives'],'False negatives — evidence for healthy class','05_false_negatives_healthy_target.png',0)]
    methods=init_saliency(model)
    for ids,title,filename,target in jobs:
        render_group(a.dataset,ids,title,a.output,filename,target,y,p,model,transform,device,methods,a.ig_steps,a.percentile,a.alpha)
    print(f'Saliency results: {a.output}')

if __name__=='__main__': main()
