"""outward.py <scene> <out.jpg> <e,n,u> <a.splat> [<b.splat>...] [--n 8] [--pitch -10] [--angle 60] [--size 640x400] [--cols 4] [--first 0]: looking out all round from one place, each file in a row of its own (gaps are magenta)"""
import argparse, os, sys, tempfile
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'); sys.path.insert(0,HERE); import cv2, numba, numpy as np, visitor
ap=argparse.ArgumentParser(); [ap.add_argument(k) for k in ('scene','out','at')]; ap.add_argument('files',nargs='+'); ap.add_argument('--n',type=int,default=8); ap.add_argument('--pitch',type=float,default=-10); ap.add_argument('--angle',type=float,default=60); ap.add_argument('--size',default='640x400'); ap.add_argument('--cols',type=int,default=4); ap.add_argument('--first',type=float,default=0); a=ap.parse_args()
src=open(f"{HERE}/near_keep.py").read(); i=src.index("\n@numba.njit(cache=True)\ndef picture("); j=src.index("\n@numba.njit",i+30); k=src.index("\n@numba.njit(parallel=True, cache=True)\ndef pictures("); m=src.index("\ndef ",k+80); d_=tempfile.mkdtemp(); open(f"{d_}/outward_draw.py","w").write("import numba, numpy as np\n"+src[i:j]+src[k:m]); sys.path.insert(0,d_); from outward_draw import pictures
numba.set_num_threads(6); W,H=(int(v) for v in a.size.split('x')); C=np.array([float(v) for v in a.at.split(',')]); f=H/2/np.tan(np.radians(a.angle/2)); Rs,ts=[],[]
for q in range(a.n):
    az=np.radians(a.first+360/a.n*q); el=np.radians(a.pitch); z=np.array([np.sin(az)*np.cos(el),np.cos(az)*np.cos(el),np.sin(el)]); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); R=np.stack([x,np.cross(z,x),z]); Rs.append(R); ts.append(-R@C)
Rs,ts=(np.ascontiguousarray(np.array(v)) for v in (Rs,ts)); L=[]
for p in a.files:
    g=visitor.load(a.scene,p); I,D=np.zeros((a.n,H,W,3),np.float32),np.zeros((a.n,H,W),np.float32); pictures(g['enu'],g['cov6'],g['opacity'],g['rgb'].astype(np.float32),Rs,ts,f,W/2,H/2,W,H,np.array([255,0,255],np.float32),I,D,visitor.fades(a.scene,p)); r=[]
    for q in range(a.n): im=I[q][...,::-1].clip(0,255).astype(np.uint8).copy(); cv2.putText(im,f"to {a.first+360/a.n*q:.0f}  {os.path.basename(p)[:22]}",(6,16),0,.45,(0,0,0),3); cv2.putText(im,f"to {a.first+360/a.n*q:.0f}  {os.path.basename(p)[:22]}",(6,16),0,.45,(0,255,255),1); r.append(im)
    L.append(r)
rows=[]
for c in range(0,a.n,a.cols):
    for r in L: q=r[c:c+a.cols]; q+=[np.zeros_like(q[0])]*(a.cols-len(q)); rows.append(np.hstack(q))
im=np.vstack(rows); cv2.imwrite(a.out,im,[1,88]); print(im.shape)
