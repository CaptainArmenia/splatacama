"""asphoto.py <scene> <file.splat> <out.jpg> <photo digits>,...
The finished splats drawn from the photos' own places, the photo above: shape, colours and dark hollows side by side. 15 s."""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2, visitor
from shore_lib import Shore
s,f,out,ids=sys.argv[1:5]; E=Shore(s); g=visitor.load(s,f); rows=[]
for q in ids.split(','):
    i=[n[4:8] for n in E.names].index(q); im=E.photo(i); w,h=960,int(round(960*E.H/E.W)); im=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA); fl=E.F*w/E.W; Rc=E.R[i]; tc=-Rc@E.C[i]
    img,T,dep,*_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],np.ones(len(g['enu']),bool),Rc.astype(float),tc.astype(float),fl,w/2,h/2,w,h,.3,.01); a=np.asarray(img,np.float32); a=a*255 if a.max()<=1.5 else a; a=a+T[...,None]*np.array([200,210,225],np.float32); rows.append(np.vstack([im,a.clip(0,255).astype(np.uint8)[...,::-1]]))
cv2.imwrite(out,np.hstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90]); print(out,rows[0].shape)
