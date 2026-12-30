"""who.py <points.npz>[,<points.npz>...] "<e,n,u>e,n,u>" <x,y> ...   the points that a view's pixel (shares of width and height, 16:9, 50 degrees high) meets, front to back, in each file: how far, where, facing how, measured or filled"""
import sys, numpy as np
F,v,*P=sys.argv[1:]; a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); w=b-a; w/=np.linalg.norm(w); r=np.cross(w,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,w); T=np.tan(np.radians(25))
for f in F.split(','):
    z=np.load(f); p=z['p'].astype(float); firm=z['firm'] if 'firm' in z.files else np.ones(len(p),bool); q=p-a; d=q@w; x=.5+q@r/np.maximum(d,1e-3)/T/16*9/2; y=.5-q@u/np.maximum(d,1e-3)/T/2; print(f)
    for s in P:
        px,py=map(float,s.split(',')); rad=z['s']*.85/np.maximum(d,1)/T/2; m=np.flatnonzero((d>1)&(np.abs(y-py)<rad+.0008)&(np.abs(x-px)<(rad+.0008)*9/16)); o=m[np.argsort(d[m])]
        # groups along the line, a new one after a gap of 1 m
        G=np.split(o,np.flatnonzero(np.diff(d[o])>1)+1) if len(o) else []
        print(f"  {s}: "+("; ".join(f"{d[g[0]]:.1f}-{d[g[-1]]:.1f} m ({len(g)}, {firm[g].mean():.0%} measured) at {p[g[0],0]:.1f},{p[g[0],1]:.1f},{p[g[0],2]:.1f} up {z['n'][g[0],2]:.2f}" for g in G[:6]) or "nothing"))
