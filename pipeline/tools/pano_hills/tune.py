# how the slope with shrubs looks in the photo and in the scene, the same view: share of the picture that is plant, how dark and how green, how large the pieces are
import sys, cv2, numpy as np
from scipy.ndimage import label, find_objects, median_filter
S=sys.argv[1]
def look(a,m):
    a=a.astype(np.float32); g=a.mean(-1); base=cv2.blur(np.where(m,g,0),(61,41))/np.maximum(cv2.blur(m.astype(np.float32),(61,41)),1e-3); hi=np.where(m,np.maximum(g,base),0); base=cv2.blur(hi,(61,41))/np.maximum(cv2.blur(m.astype(np.float32),(61,41)),1e-3); r=g/np.maximum(base,1); p=m&(r<.72); L,n=label(p); ob=find_objects(L); s=np.array([[o[1].stop-o[1].start,o[0].stop-o[0].start,(L[o]==i+1).sum()] for i,o in enumerate(ob)]) if n else np.zeros((0,3)); s=s[s[:,2]>=6]; sand=m&(r>.85); gr=lambda c:(c[1]-(c[0]+c[2])/2)/c.mean()
    return dict(share=round(float(p.sum()/m.sum()),3),plants=len(s),wide=np.percentile(s[:,0],[25,50,75,90]).round(1).tolist(),flat=round(float(np.median(s[:,1]/s[:,0])),2),dark=round(float((g[p]/base[p]).mean()),2),rgb=a[p].mean(0)[::-1].round().tolist(),green=round(float(gr(a[p].mean(0))),3),sand=a[sand].mean(0)[::-1].round().tolist(),grain=round(float((g[sand]/base[sand]).std()),3))
for nm,boxes in (('p1',((20,320,360,380),(980,300,1290,395))),('p2',((60,240,560,330),(700,230,1280,330)))):
    a=cv2.imread(f'{S}/{nm}c.png'); h=a.shape[0]//2; ph,re=a[:h],a[h:]
    for x0,y0,x1,y1 in boxes:
        m=np.zeros(ph.shape[:2],bool); m[y0:y1,x0:x1]=True; sky=lambda q:(q[...,0].astype(int)>q[...,2].astype(int)+12); print(nm,(x0,y0,x1,y1)); print('   photo',look(ph,m&~sky(ph))); print('   scene',look(re,m&~sky(re)))
