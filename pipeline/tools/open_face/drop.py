"""drop.py <in.splat> <never.py's weights.npy> <count> <out.splat>: down to a count by leaving out what carries least in all of never.py's looks; _tag.npy goes along"""
import sys, os, numpy as np
f,w,N,o=sys.argv[1:5]; b=np.fromfile(f,np.uint8).reshape(-1,32); w=np.load(w).astype(float); N=int(N); assert len(w)==len(b); k=np.sort(np.argpartition(-w,N)[:N]) if len(b)>N else np.arange(len(b)); b[k].tofile(o); t=f.replace('.splat','_tag.npy'); out=np.setdiff1d(np.arange(len(b)),k,assume_unique=True); print(f'{len(b):,} -> {len(k):,}; what went carries {100*w[out].sum()/w.sum():.3f} % of the weight, the heaviest {w[out].max() if len(out) else 0:.1e} m2')
if os.path.exists(t): np.save(o.replace('.splat','_tag.npy'),np.load(t)[k])
