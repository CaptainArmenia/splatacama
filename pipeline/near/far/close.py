"""close.py <scene> <out.jpg> <a.splat>[,<b.splat>...] " e,n,u>e,n,u@angle" ...: views at any angle, each file a row (gaps are magenta)"""
import sys, tempfile, os
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'); sys.path.insert(0,HERE); import cv2, numba, numpy as np, visitor
scene,out,files,*V=sys.argv[1:]; src=open(f"{HERE}/near_keep.py").read(); i=src.index("\n@numba.njit(cache=True)\ndef picture("); j=src.index("\n@numba.njit",i+30); k=src.index("\n@numba.njit(parallel=True, cache=True)\ndef pictures("); m=src.index("\ndef ",k+80); d_=tempfile.mkdtemp(); open(f"{d_}/close_draw.py","w").write("import numba, numpy as np\n"+src[i:j]+src[k:m]); sys.path.insert(0,d_); from close_draw import pictures
numba.set_num_threads(6); W,H=640,420; rows=[]
for p in files.split(','):
    g=visitor.load(scene,p); r=[]
    for v in V:
        v,_,ang=v.partition('@'); a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); f=H/2/np.tan(np.radians(float(ang or 50)/2)); z=(b-a)/np.linalg.norm(b-a); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); R=np.ascontiguousarray(np.stack([x,np.cross(z,x),z]))[None]; t=np.ascontiguousarray((-R[0]@a)[None]); I,D=np.zeros((1,H,W,3),np.float32),np.zeros((1,H,W),np.float32); pictures(g['enu'],g['cov6'],g['opacity'],g['rgb'].astype(np.float32),R,t,f,W/2,H/2,W,H,np.array([255,0,255],np.float32),I,D,visitor.fades(scene,p)); im=I[0][...,::-1].clip(0,255).astype(np.uint8).copy(); cv2.putText(im,os.path.basename(p)[:30],(6,16),0,.45,(0,255,255),1); r.append(im)
    rows.append(np.hstack(r))
im=np.vstack(rows); cv2.imwrite(out,im,[1,90]); print(im.shape)
