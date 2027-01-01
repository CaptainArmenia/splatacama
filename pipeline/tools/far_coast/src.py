"""The pictures of Rubio Mugre's far coast, each unrolled to the same strip: across the bearing, upwards the height over the horizon (from its own place)"""
import sys, os; sys.path[:0]=['tools','tools/pano_hills']
import numpy as np, cv2
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'
c=np.load('env2/pirca2-11-c3/cameras.npz',allow_pickle=True); NAMES=[str(q)[4:8] for q in c['names']]; RR,CC,OO=c['R'],c['C'],c['orig']
v=np.load('moving_sea/pirca2-11/video/cams.npz',allow_pickle=True); K=2720/1600; VL=v['lens'].copy(); VL[:4]*=K
B0,B1,E0,E1,PPD=-35.,85.,-5.,5.,40.
def rays(b0=B0,b1=B1,e0=E0,e1=E1,ppd=PPD):
    b,z=np.meshgrid(np.radians(np.arange(b0,b1-1e-6,1/ppd)+.5/ppd),np.radians(np.arange(e1,e0+1e-6,-1/ppd)-.5/ppd)); return np.stack([np.cos(z)*np.sin(b),np.cos(z)*np.cos(b),np.sin(z)],-1)
def cam(n):          # a photo ('0269') or a frame ('f041'): turn, place, lens, file
    if n[0]=='f': i=int(n[1:])-1; return v['R'][i],v['C'][i],VL,f'{S}fr/f_{int(n[1:]):03d}.jpg'
    i=NAMES.index(n); return RR[i],CC[i],OO[i],f'photos3/Rubio_Mugre_3/DJI_{n}.JPG'
def project(d,R,o):          # directions to pixels (as cv2.remap wants them)
    fx,fy,ox,oy,k1,k2,p1,p2=o; q=d@R.T; z=np.where(q[...,2]>1e-6,q[...,2],np.nan); x=q[...,0]/z; y=q[...,1]/z; r=x*x+y*y; s=1+k1*r+k2*r*r; bad=r>1.1; x2=fx*(x*s+2*p1*x*y+p2*(r+2*x*x))+ox; y2=fy*(y*s+p1*(r+2*y*y)+2*p2*x*y)+oy; x2[bad]=np.nan; y2[bad]=np.nan; return x2-.5,y2-.5
def turn(w): return cv2.Rodrigues(np.asarray(w,float))[0]          # a small turn in the site's own frame (east, north, up), put before the camera's
def strip(n,w=(0,0,0),d=None,im=None):
    R,C,o,f=cam(n); d=rays() if d is None else d; im=cv2.imread(f) if im is None else im; x,y=project(d@turn(w),R,o); ok=np.isfinite(x)&(x>2)&(y>2)&(x<im.shape[1]-3)&(y<im.shape[0]-3); q=cv2.remap(im,np.where(ok,x,-9).astype(np.float32),np.where(ok,y,-9).astype(np.float32),cv2.INTER_LINEAR); return q,ok
SEAMS=[-66.,-20.,26.,71.]          # where the 360 photo's stitched pieces meet, roughly, by its own bearings
_P=None
def pano():
    global _P
    if _P is None:
        from panolib import Pano
        _P=Pano('pirca2-11','~/datasets/pircas360/DJI_0016.JPG',app='~/repos/splatacama-publish').load()
    return _P
def pstrip(w=(0,0,0),d=None):
    d=rays() if d is None else d; return pano().look(d@turn(w))
