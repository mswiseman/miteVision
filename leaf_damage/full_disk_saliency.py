#!/usr/bin/env python3
"""Sliding-window full-disk saliency, adapted from the executed epoch-48 example."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm
from evaluate import add_model_args, load_model, plt
from saliency import init_saliency, normalize_map, overlay

PATCH_SIZE=448


def window_positions(length, patch_size, stride):
    positions=list(range(0,length-patch_size+1,stride))
    if positions[-1]!=length-patch_size: positions.append(length-patch_size)
    return positions


def stitch(image, model, transform, device, stride=224):
    from captum.attr import LayerAttribution
    gradcam, _, guided_gradcam, _ = init_saliency(model)
    H,W=image.shape[:2]; S=PATCH_SIZE
    padded=np.pad(image,((0,max(0,S-H)),(0,max(0,S-W)),(0,0)),mode='edge')
    PH,PW=padded.shape[:2]
    coords=[(y,x) for y in window_positions(PH,S,stride) for x in window_positions(PW,S,stride)]
    prob,cam_sum,guided_sum,weighted,weight=[np.zeros((PH,PW),np.float32) for _ in range(5)]
    window=np.hanning(S); blend=np.maximum(np.outer(window,window).astype(np.float32),.01)
    rows=[]
    print(f'Original image: {W} × {H} pixels; patches: {len(coords)}')
    for y,x in tqdm(coords,desc='Processing full leaf disk'):
        patch=padded[y:y+S,x:x+S]
        tensor=transform(patch.copy()).unsqueeze(0).to(device)
        with torch.no_grad(): probability=model(tensor).softmax(1)[0,1].item()
        tensor=tensor.detach().requires_grad_(True); model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            cam=gradcam.attribute(tensor,target=1,relu_attributions=True)
            cam=LayerAttribution.interpolate(cam,(S,S),interpolate_mode='bilinear')
            guided=guided_gradcam.attribute(tensor,target=1,interpolate_mode='bilinear')
        cam=np.maximum(cam.squeeze().detach().cpu().numpy(),0)
        guided=guided.abs().mean(1).squeeze().detach().cpu().numpy()
        region=(slice(y,y+S),slice(x,x+S))
        prob[region]+=probability*blend
        cam_sum[region]+=cam*blend
        guided_sum[region]+=guided*blend
        weighted[region]+=guided*probability*blend
        weight[region]+=blend
        rows.append((x,y,probability))
    # Positive blend floor and edge-anchored windows ensure full coverage.
    assert weight.min()>0
    for a in (prob,cam_sum,guided_sum,weighted): np.divide(a,weight,out=a)
    return (prob[:H,:W],cam_sum[:H,:W],guided_sum[:H,:W],weighted[:H,:W]),rows


def write_results(image, maps, rows, a):
    probability,cam_raw,guided_raw,weighted_raw=maps
    cam,guided,weighted=[normalize_map(v,a.percentile) for v in maps[1:]]
    # Unmasked classification, including background; thresholds are illustrative.
    cls=np.full((*probability.shape,3),[255,210,40],dtype=np.uint8)
    cls[probability<=a.healthy_threshold]=[50,180,80]
    cls[probability>=a.damage_threshold]=[230,45,35]
    a.output.mkdir(parents=True,exist_ok=True)
    # Downsample only for the display figure, never for model inference or raw maps.
    # This also avoids making several full-resolution RGBA copies of large images.
    step=max(1,int(np.ceil(max(image.shape[:2])/2000)))
    view=image[::step,::step]
    fig,axes=plt.subplots(2,3,figsize=(18,12))
    axes[0,0].imshow(view); axes[0,0].set_title('Original leaf disk')
    im=axes[0,1].imshow(probability[::step,::step],cmap='RdYlGn_r',vmin=0,vmax=1)
    axes[0,1].set_title('Mite damage probability'); fig.colorbar(im,ax=axes[0,1],fraction=.046,pad=.04)
    for ax,m,title in [(axes[0,2],cam,'Grad-CAM'),(axes[1,0],guided,'Guided Grad-CAM'),(axes[1,2],weighted,'Probability-weighted Guided Grad-CAM')]:
        ax.imshow(overlay(view,m[::step,::step],a.alpha)); ax.set_title(title)
    axes[1,1].imshow(view); axes[1,1].imshow(cls[::step,::step],alpha=.4)
    axes[1,1].set_title('Classification map\nGreen: healthy | Yellow: uncertain | Red: damage')
    for ax in axes.flat: ax.axis('off')
    fig.suptitle('Full leaf disk — Mite damage detection',fontsize=22,fontweight='bold')
    fig.tight_layout(); fig.savefig(a.output/'full_disk_saliency.png',dpi=200,bbox_inches='tight',facecolor='white'); plt.close(fig)
    with (a.output/'patch_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['x','y','damage_probability']); w.writerows(rows)
    probs=np.array([r[2] for r in rows]); summary={'image':a.image.name,'width':image.shape[1],'height':image.shape[0],
        'patch_size':PATCH_SIZE,'stride':a.stride,'patches_analyzed':len(rows),'mean_patch_damage_probability':float(probs.mean()),
        'positive_patches_at_0.5':int((probs>=.5).sum()),'healthy_threshold':a.healthy_threshold,'damage_threshold':a.damage_threshold,
        'leaf_mask_applied':False}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
    if not a.figures_only:
        np.savez_compressed(a.output/'full_disk_maps.npz',probability=probability,gradcam_raw=cam_raw,
            guided_gradcam_raw=guided_raw,weighted_saliency_raw=weighted_raw,gradcam_normalized=cam,
            guided_gradcam_normalized=guided,weighted_saliency_normalized=weighted)
        # Save scalar visualizations at full resolution one at a time.
        for name,m,cmap in [('damage_probability',probability,'RdYlGn_r'),('gradcam',cam,'inferno'),
                            ('guided_gradcam',guided,'inferno'),('weighted_saliency',weighted,'inferno')]:
            plt.imsave(a.output/(name+'.png'),m,cmap=cmap,vmin=0,vmax=1)
        Image.fromarray(cls).save(a.output/'classification.png')
    print(f'Full-disk results: {a.output}')


def main():
    parser=add_model_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('results/full_disk'))
    parser.add_argument('--stride',type=int,default=224)
    parser.add_argument('--percentile',type=float,default=99)
    parser.add_argument('--alpha',type=float,default=.65)
    parser.add_argument('--healthy-threshold',type=float,default=.2)
    parser.add_argument('--damage-threshold',type=float,default=.8)
    parser.add_argument('--figures-only',action='store_true',help='Skip large NPZ and individual full-size map PNGs')
    a=parser.parse_args()
    if not 0<a.stride<=PATCH_SIZE or not 0<a.percentile<=100 or not 0<=a.alpha<=1 or not 0<=a.healthy_threshold<a.damage_threshold<=1:
        parser.error('Invalid stride, percentile, alpha or threshold values')
    model,transform,device=load_model(a.checkpoint,a.device,a.means,a.stds)
    with Image.open(a.image) as f: image=np.asarray(f.convert('RGB'))
    maps,rows=stitch(image,model,transform,device,a.stride)
    write_results(image,maps,rows,a)

if __name__=='__main__': main()
