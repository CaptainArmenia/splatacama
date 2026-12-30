# the single-photo depths of the panorama's pieces put to metres on the straightened panorama's grid: a line in logarithms against what is measured, then the leftovers carried on smoothly; tested by hiding the measured rock's upper degrees
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt, median_filter
S=sys.argv[1]; T=np.load(S+'/true.npz'); ppd,e0,e1=int(T['ppd']),float(T['e0']),float(T['e1']); H,W=T['points'].shape; Q=2; ppd2=ppd//Q; H2,W2=H//Q,W//Q          # worked at 12 a degree
def down(Z):          # the nearest measured distance in each cell of Q x Q
    z=np.where(Z>0,Z,1e9)[:H2*Q,:W2*Q].reshape(H2,Q,W2,Q).min((1,3)); return np.where(z<1e8,z,0)
MZ=down(T['points']); FZ=down(T['firm']); P=Pano('pirca2-09','~/datasets/pircas360/DJI_0175.JPG'); B=np.load(S+'/bend.npz'); q=float(B['q'])
b,e=np.meshgrid((np.arange(W2)+.5)/ppd2,e1-(np.arange(H2)+.5)/ppd2); iy,ix=((float(B['e1'])-e)*q-.5).clip(0,B['up'].shape[0]-1),(b*q-.5)%B['up'].shape[1]; U,V=(map_coordinates(B[k],[iy,ix],order=1,mode='grid-wrap') for k in ('across','up')); bb,ee=np.radians(b+U),np.radians(e+V); D=np.stack([np.cos(ee)*np.sin(bb),np.cos(ee)*np.cos(bb),np.sin(ee)],-1)
J=json.load(open(S+'/mono/tiles.json')); R={}
for n,t in J.items():
    z=np.load(f'{S}/mono/{n}.npz'); k=[c for c in z.files if c.startswith('d0_')][-1]; m=z[k]; sk=z['s'+k[1:]]; h,w=m.shape; A=np.array(t['R']); c=D@A.T; f=t['f']*w/t['w']; u,v=c[...,0]/c[...,2]*f+w/2-.5,c[...,1]/c[...,2]*f+h/2-.5; ok=(c[...,2]>.1)&(u>2)&(v>2)&(u<w-3)&(v<h-3); g=lambda x:cv2.remap(x.astype(np.float32),np.where(ok,u,0).astype(np.float32),np.where(ok,v,0).astype(np.float32),cv2.INTER_LINEAR)
    edge=np.minimum(np.minimum(u,w-3-u)/w*4,np.minimum(v,h-3-v)/h*4).clip(0,1); R[n]=dict(x=np.where(ok,np.log(np.maximum(g(m),1e-6)/c[...,2].clip(.1)),np.nan),sky=np.where(ok,g(sk),np.nan),w=np.where(ok,edge,0))
sky=np.nanmean(np.stack([r['sky'] for r in R.values()]),0)>.5
def fit(meas,names,say=False,s0=1.0,s1=5.0):          # one map of distances from all pieces, tied to `meas`
    num,den=np.zeros((H2,W2)),np.zeros((H2,W2)); y=np.log(np.maximum(meas,1e-3)); have=(meas>0)&~sky
    for n in names:
        r=R[n]; m=have&(r['w']>.05)
        if m.sum()<400: continue
        x_,y_=r['x'][m],y[m]; w=np.ones(len(x_)); A=np.stack([x_,np.ones(len(x_))],1)
        for _ in range(20): c=np.linalg.lstsq(A*w[:,None],y_*w,rcond=None)[0]; d=np.abs(y_-A@c); w=1/np.sqrt(np.maximum(d,.02))
        if say: print(f'  {n}: {m.sum():6d} measured, slope {c[0]:.2f}, half within {np.median(d)*100:.1f}%, nine of ten within {np.percentile(d,90)*100:.0f}%')
        if not .5<c[0]<2.2: continue
        num+=np.where(r['w']>0,(c[0]*np.nan_to_num(r['x'])+c[1])*r['w'],0); den+=r['w']
    p=num/np.maximum(den,1e-9); p[den<=0]=np.nan; res=np.where(have,y-p,0); ok=have&np.isfinite(p)&(np.abs(res)<.5)
    # what is left over, carried on: close by exactly, farther off its broad average
    o=np.zeros_like(p); got=np.zeros_like(p)
    for s in (.25,.7,2,6,15):
        g=lambda m:gaussian_filter(m,s*ppd2,mode=('nearest','wrap'),truncate=3); n_=g(ok.astype(float)); f_=g(np.where(ok,res,0))/np.maximum(n_,1e-9); k=np.clip(n_/.15,0,1)*(1-got); o+=k*f_; got+=k
    return p+o,p
if __name__=='__main__':
    names=[n for n in R]; print('wide and narrow pieces against what is measured:'); full,raw=fit(MZ,names,True)
    # test: hide the upper degrees of what is measured, where the hill goes on above
    top=np.where((MZ>0).any(0),(MZ>0).argmax(0),-1); rows=np.arange(H2)[:,None]
    for hide in (2,4,6):
        hid=(rows<top[None]+hide*ppd2)&(top[None]>=0); t=np.where(hid,0,MZ); est,_=fit(t,names); est_w,_=fit(t,[n for n in names if n[0]=='w']); z=(MZ>0)&hid&~sky
        for lo,hi in ((0,100),(100,120),(120,150),(150,200),(280,360)):
            k=z&(b>=lo)&(b<hi)
            if k.sum()>300: d=est[k]-np.log(MZ[k]); d2=est_w[k]-np.log(MZ[k]); print(f'hidden: upper {hide} deg, bearing {lo}-{hi}: {k.sum()} places, off by {np.median(d)*100:+.1f}% (half within {np.median(np.abs(d))*100:.1f}%, nine of ten {np.percentile(np.abs(d),90)*100:.0f}%); wide pieces alone {np.median(d2)*100:+.1f}% ({np.median(np.abs(d2))*100:.1f}%)')
    np.savez_compressed(S+'/lift.npz',full=np.exp(full),raw=np.exp(raw),sky=sky,ppd=ppd2,e0=e0,e1=e1)
