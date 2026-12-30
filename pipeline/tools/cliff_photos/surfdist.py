import sys; sys.path[:0]=['tools/cliff_photos','tools']; import cv2, numpy as np
from tilelib import *
S='near/pirca2-05/cliff/look/'; s=Src(S+'w'); C=np.asarray(s.L['panob'][2],float).ravel()[:3]; print('panob at',C.round(2), 'c0024' in s.L, 'c0023' in s.L)
st=1/40; b=np.arange(6.0,16.3,st); e=np.arange(.9,-3.6,-st); B,E_=np.meshgrid(np.radians(b),np.radians(e)); D=np.stack([np.sin(B)*np.cos(E_),np.cos(B)*np.cos(E_),np.sin(E_)],-1)
def gray(p): g=cv2.cvtColor(np.clip(p,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32); return cv2.GaussianBlur(g,(0,0),.8)
def cen(n): q=s.L[n]; return np.asarray(q[2],float).ravel()[:3]
p0,ok0=s.cut('panob',D); g0=gray(p0); cv2.imwrite(S+'sd_p.png',p0.astype(np.uint8))
def ncc(a,b,m,w):
    k=(w,w); f=lambda x:cv2.boxFilter(x.astype(np.float32),-1,k); n=f(m); ma,mb=f(a*m)/n.clip(1e-3),f(b*m)/n.clip(1e-3); va,vb=f(a*a*m)/n.clip(1e-3)-ma**2,f(b*b*m)/n.clip(1e-3)-mb**2; c=f(a*b*m)/n.clip(1e-3)-ma*mb; r=c/np.sqrt((va*vb).clip(1e-3)); r[n<.8]=-1; r[va<20]=-1; return r
T=1/np.linspace(1/85,1/260,70); best={}
for n in ('c0024','c0023','c0022'):
    try: C2=cen(n)
    except Exception as x: print(n,x); continue
    V=[]
    for t in T:
        P=C+t*D; d=P-C2; d/=np.linalg.norm(d,axis=-1,keepdims=True); q,ok=s.cut(n,d); V.append(ncc(g0,gray(q),(ok&ok0).astype(np.float32),41))
        if abs(t-122)<2 or abs(t-160)<2.5: cv2.imwrite(S+f'sd_{n}_{int(t)}.png',q.astype(np.uint8))
    V=np.stack(V); k=V.argmax(0); m=V.max(0); best[n]=(T[k],m,V); print(n,'at',C2.round(1),'good cells',int((m>.6).sum()))
    for bb in np.arange(7,16.3,1):
        print('  bearing',bb,[(round(float(ee),1),int(T[k[y,x]]),round(float(m[y,x]),2)) for ee in (.2,-.3,-.8,-1.3,-1.8,-2.3) for y,x in [(int((.9-ee)/st),int((bb-6)/st))] if m[y,x]>.45])
np.savez(S+'w/surfdist.npz',T=T,b=b,e=e,**{n+'_d':v[0] for n,v in best.items()},**{n+'_m':v[1] for n,v in best.items()})
