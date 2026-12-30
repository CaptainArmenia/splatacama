"""pictures of any of the photos turned towards a place: straight, one scale, no distortion"""
import sys; sys.path[:0]=['tools/pano_hills','tools']; import numpy as np, cv2, os, json, math; from shore_lib import Shore; from panolib import Pano
S0='pirca2-05-c3'; OLD=os.path.expanduser('~/datasets/pircas2/Pirka 5/')
class Src:
    def __init__(s,W0):
        s.E=Shore(S0); s.o=np.load(W0+'/old_reg.npz',allow_pickle=True); s.L={}
        for i,n in enumerate(s.E.names): s.L['c'+n[4:8]]=(os.path.join(str(s.E.c['photos']),n),s.E.R[i],s.E.C[i],s.E.c['orig'][i])
        for n,R,c in zip(s.o['names'],s.o['R'],s.o['C']): s.L['o'+str(n)[4:8]]=(OLD+str(n),R,c,s.o['cam'])
        f=W0+'/pano_pose.npz'; s.P=None
        if os.path.exists(f): z=np.load(f); s.L['pano']=('pano',z['R'],z['C'],None)
        f=W0+'/turns2.npz'
        if os.path.exists(f) and s.L.get('pano'):
            z,q=np.load(f),np.load(W0+'/pieces.npz')
            for n,R,C in zip(z['names'],z['R'],z['C']): s.L['pano'+str(n)[0]]=('pano',R.T@q['R']@q['M'],C,None)          # its stitched pieces, each with its own turn and place (turns_far.py)
        g=W0+'/seam.npz'; s.seam=np.load(g)['row'] if os.path.exists(g) else None; s.turn={'pano'+str(n)[0]:R for n,R in zip(np.load(f)['names'],np.load(f)['R'])} if os.path.exists(f) else {}
        f=W0+'/turnleft.npz'
        if os.path.exists(f) and s.L.get('pano'): z,q=np.load(f),np.load(W0+'/pieces_left.npz'); s.L['panob']=('pano',z['R'].T@q['R']@q['M'],z['C'],None)          # the piece to the left of the seam at 16.8 degrees (turn_left.py)
        s.im={}
    def raw(s,n):
        if n not in s.im: s.im[n]=cv2.imread(s.L[n][0])
        return s.im[n]
    def cut(s,n,D,soft=True,fout=2400.):          # D: directions in the scene's frame, h x w x 3
        f,R,C,cam=s.L[n]
        if f=='pano':
            if s.P is None: s.P=Pano('pirca2-05','~/datasets/pircas360/DJI_0281.JPG').load()
            s.P.M=R; s.P.C=C; u,v=s.P.pix(D); ok=np.ones(D.shape[:2],bool)
            if n=='panob': b_=np.degrees(np.arctan2(D[...,0],D[...,1])); ok=(b_>-2)&(b_<16.4)
            elif n!='pano' and s.seam is not None:          # only its own side of the seam, and the stretch where the seam is known
                o=D@s.turn[n].T; z_=np.maximum(o[...,2],1e-3); x0=o[...,0]/z_*2400+1500; y0=o[...,1]/z_*2400+850; row=np.interp(x0,np.arange(3000),s.seam); ok=(o[...,2]>.1)&(x0>860)&(x0<2620)&((y0<row-22) if n=='panou' else (y0>row+22))
            return cv2.remap(s.P.im,u.astype(np.float32),v.astype(np.float32),cv2.INTER_CUBIC if not soft else cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP),ok
        x=D@R.T; z=np.maximum(x[...,2],1e-3); X,Y=x[...,0]/z,x[...,1]/z; fx,fy,ox,oy,k1,k2,p1,p2=cam; r2=X*X+Y*Y; rad=1+k1*r2+k2*r2*r2; u=fx*(X*rad+2*p1*X*Y+p2*(r2+2*X*X))+ox-.5; v=fy*(Y*rad+p1*(r2+2*Y*Y)+2*p2*X*Y)+oy-.5; im=s.raw(n); ok=(x[...,2]>.05)&(u>1)&(v>1)&(u<im.shape[1]-2)&(v<im.shape[0]-2)&(np.abs(X)<1.5)&(np.abs(Y)<1.5)
        if soft and fx/fout>1.2: im=cv2.GaussianBlur(im,(0,0),.42*fx/fout)
        return cv2.remap(im,np.where(ok,u,-9).astype(np.float32),np.where(ok,v,-9).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0)),ok
def water(s,n,D,im):          # sea, surf and the far coast in a turned picture of photo n: D directions, im the picture (BGR). Every photo has its own rule: a colour rule for all of them took hazy dark rock for water
    b=(np.degrees(np.arctan2(D[...,0],D[...,1]))+180)%360-180; el=np.degrees(np.arcsin(D[...,2])); J=im.astype(int); lum=.11*J[...,0]+.59*J[...,1]+.3*J[...,2]; blue=J[...,0]-J[...,2]; k3,k7=np.ones((3,3),np.uint8),np.ones((7,7),np.uint8)
    tidy=lambda w:cv2.morphologyEx(cv2.morphologyEx(w.astype(np.uint8),cv2.MORPH_OPEN,k3),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
    if n=='panob': w=((blue>12)&(lum>62)|(lum>150))&((b<11.6)&(el>-5.2)|(el>-1.)); w|=(el>-.12)&(el<1.3)&(lum>84); return tidy(w)
    if n=='o0188': return tidy((b<13.9)&(el<1.)&(el>-1.2)&((blue>10)&(lum>70)|(lum>105)))
    if n in ('panou','panol','pano'): return np.zeros(b.shape,bool)
    m=np.zeros(b.shape,bool)
    if n[0]=='c':
        k=next(q for q in s.E.names if q[4:8]==n[1:5]); f=f'{s.E.D}/shore_mask/{k}.png'
        if os.path.exists(f):
            M=cv2.imread(f,0); x=D@s.L[n][1].T; z=np.maximum(x[...,2],1e-3); u=x[...,0]/z*s.E.F+s.E.W/2-.5; v=x[...,1]/z*s.E.F+s.E.H/2-.5; m=cv2.remap((M==2).astype(np.uint8),u.astype(np.float32),v.astype(np.float32),cv2.INTER_NEAREST,borderValue=0)>0
        if n in ('c0011','c0012'): m&=(b<14.)|(el>-.75); m|=(b<17.4)&(el>-.02)&(el<1.3)&(lum>84)
    return m
def blind(n,D):          # a stretch of a photo that is not used: another one shows it better
    b=(np.degrees(np.arctan2(D[...,0],D[...,1]))+180)%360-180; return (b<12.3) if n=='o0188' else np.zeros(b.shape,bool)
def aim(C,to=None,b=None,e=None):          # a level camera looking at a place, or along a bearing
    if to is not None: d=np.asarray(to,float)-C
    else: b,e=math.radians(b),math.radians(e); d=np.array([math.sin(b)*math.cos(e),math.cos(b)*math.cos(e),math.sin(e)])
    d=d/np.linalg.norm(d); r=np.cross(d,[0,0,1.]); r/=np.linalg.norm(r); return np.stack([r,-np.cross(r,d),d])
def dirs(R,f,w,h): X,Y=np.meshgrid((np.arange(w)+.5-w/2)/f,(np.arange(h)+.5-h/2)/f); d=np.stack([X,Y,np.ones_like(X)],-1)@R; return d/np.linalg.norm(d,axis=-1,keepdims=True)
