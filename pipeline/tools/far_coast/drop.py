"""The old far bank's splats, which would stand blurred in front of the photographed one, out of a finished file; all others stay as they are, byte for byte"""
import sys; sys.path[:0]=['tools']
import numpy as np, visitor
src,out,R=sys.argv[1],sys.argv[2],float(sys.argv[3])
raw=np.fromfile(src,np.uint8).reshape(-1,32); p=visitor.load('pirca2-11-c3',src)['enu']; assert len(p)==len(raw); d=np.hypot(p[:,0],p[:,1]); k=d<R; raw[k].tofile(out); print(out.split('/')[-1],len(raw),'->',int(k.sum()),'taken out',int((~k).sum()),'nearest of them',round(float(d[~k].min())),'farthest left',round(float(d[k].max())))
