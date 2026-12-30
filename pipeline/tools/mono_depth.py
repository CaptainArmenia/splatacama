"""One photo's relative depth with Depth Anything 3 (DA3MONO-LARGE, Apache 2.0), for surround_headland.py: the whole photo and, finer, pieces of it.

Needs the model's code (git clone --depth 1 https://github.com/ByteDance-Seed/depth-anything-3) and its weights in the Hugging Face cache. torch 2.7.1: newer ones lack what it uses.

usage: DA3=<that clone> uv run --no-project --python 3.12 --with torch==2.7.1 --with torchvision==0.22.1 --with einops --with safetensors --with omegaconf --with addict --with "numpy<2" \
         --with pillow --with opencv-python-headless --with huggingface_hub --with scipy python tools/mono_depth.py <dir>/mono/<photo>.npz <photo> [x0,y0,x1,y1 as shares of the photo] ...
Writes d<piece>_<long side> (depth, no unit), b<piece> (its place in the photo); piece 0 is the whole photo.
"""
import sys, json, glob, os, time
sys.path.insert(0, os.path.join(os.environ['DA3'], 'src'))
import torch,numpy as np
from PIL import Image,ImageOps
from safetensors.torch import load_file
from depth_anything_3.cfg import create_object
from omegaconf import OmegaConf
d=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--depth-anything--DA3MONO-LARGE/snapshots/*'))[0]
cfg=json.load(open(d+'/config.json'))['config']; m=create_object(OmegaConf.create(cfg)); w=load_file(d+'/model.safetensors'); w={k.removeprefix('model.'):v for k,v in w.items()}; print(m.load_state_dict(w,strict=False)); m=m.to('mps').eval()
# (MANY=<jobs.json>: [[out.npz, photo, "x0,y0,x1,y1"], ...], one piece each, saved as piece 0; the model is loaded once. A whole photo at 2016 is slow and fills the graphics chip's memory: half of it, no)
jobs=json.load(open(os.environ['MANY'])) if 'MANY' in os.environ else [[sys.argv[1],sys.argv[2],None]]
for to_,from_,part in jobs:
    im=ImageOps.exif_transpose(Image.open(from_)).convert('RGB'); W,H=im.size; out={}
    for n,b in enumerate([part] if part else ['0,0,1,1']+sys.argv[3:]):
        b=[float(q) for q in b.split(',')]; c=im.crop((round(b[0]*W),round(b[1]*H),round(b[2]*W),round(b[3]*H)))
        for L in map(int, os.environ.get("LONG", "1008,1512").split(",")):
            k=L/max(c.size); s=[max(14,round(q*k/14)*14) for q in c.size]; x=np.asarray(c.resize(s,Image.LANCZOS),np.float32)/255; x=(x-[.485,.456,.406])/[.229,.224,.225]; x=torch.from_numpy(x.transpose(2,0,1)[None,None].astype(np.float32)).to('mps'); t=time.time()
            with torch.inference_mode(): o=m(x)
            out[f'd{n}_{L}']=o['depth'].squeeze().float().cpu().numpy(); out[f's{n}_{L}']=o['sky'].squeeze().float().cpu().numpy() if 'sky' in o else 0; out[f'b{n}']=np.array(b); print(b,L,out[f'd{n}_{L}'].shape,np.percentile(out[f'd{n}_{L}'],[1,50,99]),round(time.time()-t,1),flush=True)
    np.savez(to_,**out)
