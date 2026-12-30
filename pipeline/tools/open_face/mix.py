"""mix.py <points.npz> <zone.npz> <out.npz> <fine factor> <coarse factor> [margin m = .45]
Step 4. The points the training starts from: close together in the zone and round it, far apart elsewhere (those only stand in for the rest of the hill while the training runs, and are thrown away after it). Without this 2.8 million points became 2.8 million splats. The factors are times the points' own spacing (3.5 cm: 1.6 and 4.2 for computers, 3.2 and 6 for phones)."""
import sys, subprocess, numpy as np, os
from scipy.spatial import cKDTree
src,zone,out,fine,coarse=sys.argv[1:6]; g=float(sys.argv[6]) if len(sys.argv)>6 else .45; z=np.load(src); core=np.load(zone)['core'].astype(float); d,_=cKDTree(core).query(z['p'].astype(float),distance_upper_bound=g,workers=8); inn=np.isfinite(d); R=[]
for m,f,t in ((inn,fine,'in'),(~inn,coarse,'out')):
    a,b=f'{out[:-4]}_{t}0.npz',f'{out[:-4]}_{t}1.npz'; np.savez(a,**{k:z[k][m] for k in z.files}); subprocess.run([sys.executable,'tools/near_thin.py',a,b,f],check=True); R.append(dict(np.load(b))); os.remove(a); os.remove(b)
np.savez(out,**{k:np.concatenate([r[k] for r in R]) for k in R[0]}); print(out,f"{len(R[0]['p']):,} in the zone, {len(R[1]['p']):,} outside; spacing {np.median(R[0]['s']):.3f} and {np.median(R[1]['s']):.3f} m")
