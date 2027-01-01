"""The bay as it lies: the scene's frame F leans; L is level (its sea is the scene's drawn sea). Elevation data as rays meet it"""
import sys; from src import *
LEAN=np.radians([-.15,.62]); SEA=-4.02; RE=6371000*1.15; V0=np.array([-.78,5.76,8.37])
def level_turn(le=LEAN):          # F -> L as a matrix (acts on columns)
    e,n=le; t=np.hypot(e,n); u=np.array([e/t,n/t,0.]); z=np.array([0,0,1.]); return np.eye(3)+(np.cos(t)-1)*(np.outer(u,u)+np.outer(z,z))+np.sin(t)*(np.outer(u,z)-np.outer(z,u))
Q=level_turn(); toL=lambda X:X@Q.T; toF=lambda X:X@Q
_D=np.load('env2/pirca2-11-c3/dem_patch.npz'); _g=_D['z']; _h=float(_D['half']); _s=float(_D['step']); _fg=_D['far_z']; _fh=float(_D['far_half']); _fs=float(_D['far_step'])
def dem(e,n):          # metres in L; beyond 5 km the coarse one (the Earth's curve is in it already)
    sh=e.shape; e,n=e.ravel().astype(np.float32),n.ravel().astype(np.float32); o=np.empty(e.size,np.float32); CH=30000
    for i in range(0,e.size,CH):
        a,b=e[i:i+CH],n[i:i+CH]; near=(np.abs(a)<_h-20)&(np.abs(b)<_h-20); z1=cv2.remap(_g,((a+_h)/_s).reshape(-1,1),((_h-b)/_s).reshape(-1,1),cv2.INTER_LINEAR)[:,0]; z2=cv2.remap(_fg,((a+_fh)/_fs).reshape(-1,1),((_fh-b)/_fs).reshape(-1,1),cv2.INTER_LINEAR)[:,0]; o[i:i+CH]=np.where(near,z1,z2)
    return o.reshape(sh)
def hit(C,d,lo=250.,hi=15000.,lift=0.):          # first meeting of lines of sight (level frame, C one place, d many) with the land; nan: none
    t=np.exp(np.linspace(np.log(lo),np.log(hi),900)); h=np.hypot(d[:,0],d[:,1]); out=np.full(len(d),np.nan)
    for i in range(0,len(d),2000):
        q=d[i:i+2000]; e=C[0]+t[None]*q[:,0:1]; n=C[1]+t[None]*q[:,1:2]; z=C[2]+t[None]*q[:,2:3]; g=dem(e,n)+lift; land=g>SEA+1.5+lift-(t**2)/(2*RE)
        under=(z<g)&land; k=under.argmax(1); ok=under.any(1); k0=np.maximum(k-1,0); r=np.arange(len(q)); a=(z-g)[r,k0]; b=(z-g)[r,k]; f=np.where(k>0,a/np.maximum(a-b,1e-6),0).clip(0,1); out[i:i+2000]=np.where(ok,t[k0]+(t[k]-t[k0])*f,np.nan)
    return out
