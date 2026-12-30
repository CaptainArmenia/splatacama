"""calm.py <scene> <file.splat> " <e,n,u>" <radius> <most brightness>
New splats (tag 1) round a place no brighter than that, in place: a rim of sunlit stone that shone like snow against the shaded side."""
import sys; sys.path.insert(0,'tools'); import numpy as np, visitor
s,f,q,r,L=sys.argv[1:6]; q=np.array([float(v) for v in q.strip().split(',')]); g=visitor.load(s,f); t=np.load(f.replace('.splat','_tag.npy'))==1; l=g['rgb'].astype(float)@[.3,.59,.11]; m=t&(np.linalg.norm(g['enu']-q,axis=1)<float(r))&(l>float(L)); b=np.fromfile(f,np.uint8).reshape(-1,32); b[m,24:27]=(b[m,24:27]*(float(L)/l[m])[:,None]).round().astype(np.uint8); b.tofile(f); print(f'{int(m.sum())} calmed in {f}')
