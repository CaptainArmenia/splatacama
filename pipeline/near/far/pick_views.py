"""pick_views.py <scene> [n]   n views (6) of a scene's new shore rocks, from where they are (shore/<scene>/f.npz): the bearings that show the most of them, from the visitors' circle at eye height and from above. One line, for lookp.sh"""
import sys, os, numpy as np
sys.path.insert(0,os.path.expanduser('~/datasets/pircas-work/tools')); import visitor, near_middle, scene_check
s=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 6; W=os.path.expanduser('~/datasets/pircas-work'); z=np.load(f'{W}/shore/{s}/f.npz'); p,sz=z['p'].astype(float),z['s'].astype(float); L=visitor.limits(s); R=L['around']; site=visitor.site(s)
land=scene_check.versions(scene_check.deployed(),site)[1]; H=near_middle.painted(f'{W}/env2/app',f'{site}_land_{land}'); r=np.hypot(p[:,0],p[:,1]); b=np.degrees(np.arctan2(p[:,0],p[:,1]))%360; w=(sz/np.maximum(r,20))**2*1e4          # solid angle, roughly
h=np.zeros(360); np.add.at(h,b.astype(int)%360,w); k=np.ones(41); hs=np.convolve(np.r_[h,h,h],k,'same')[360:720]; got=[]
for i in range(n):
    B=int(hs.argmax());
    if hs[B]<=0: break
    d=np.abs((b-B+180)%360-180)<20; c=p[d]; ww=w[d]; far=np.average(np.hypot(c[:,0],c[:,1]),weights=ww); t=np.average(c,axis=0,weights=ww); up=[3.,9.,4.,18.,3.,12.][i%6]; back=min(R*.6,14.) if up<10 else min(R*.9,20.); th=np.radians(B); e,m=-back*np.sin(th)*.5,-back*np.cos(th)*.5; g=float(H(np.array([e]),np.array([m]))[0]); got.append(f'{e:.0f},{m:.0f},{max(g,0)+up:.1f}>{t[0]:.0f},{t[1]:.0f},{t[2]:.0f}'); dd=np.abs((np.arange(360)-B+180)%360-180); hs=np.where(dd<34,hs*.05,hs); h=h*(dd>=20)
    print(f'{B:3d} deg, {far:.0f} m out: {got[-1]}',file=sys.stderr)
print('\n'.join(got))
