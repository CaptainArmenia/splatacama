"""coast.py <version> <pic.jpg>: the far coast to the north in the land's picture, from the 360 photo's left piece (bearings -3 to 16.4: real; 16.4 to 25, hidden there behind the headland: mirrored, made up; -10.4 to -3.2, behind a rock stack: the old painting in the new colours)"""
import sys,os; sys.path[:0]=['tools/cliff_photos','tools']; import cv2, numpy as np
from shore_lib import Land
S='near/pirca2-05/cliff/look/'; A='env2/app'; name='pirca2-05_land_'+sys.argv[1]; m={}; exec(compile(open(S+'tilelib.py').read().replace("ok=(b_>-2)&(b_<16.4)","ok=(b_>-40)&(b_<16.4)"),'t','exec'),m); s=m['Src'](S+'w'); C=np.asarray(s.L['panob'][2],float).ravel()[:3]
def D_(b,e): B,E=np.radians(b),np.radians(e); return np.stack([np.sin(B)*np.cos(E),np.cos(B)*np.cos(E),np.sin(E)],-1)
hb,he=1/60,1/120; b=np.arange(-18,16.34,hb); e=np.arange(1.6,-.45,-he); BB,EE=np.meshgrid(b,e); p,_=s.cut('panob',D_(BB,EE),fout=3400.); p=p.astype(np.float32); lum=p.mean(-1)
# the rock in the surf, before the coast: covered with the coast to the left of it
k=((lum<78)&(BB>12.4)).astype(np.uint8); n,lab,st,_=cv2.connectedComponentsWithStats(k); r=np.isin(lab,[i for i in range(1,n) if st[i,4]>1500]); r=cv2.dilate(r.astype(np.uint8),np.ones((9,9),np.uint8))>0
for y in range(p.shape[0]):
    x=np.flatnonzero(r[y])
    if len(x): xl=x[0]; j=np.arange(xl,x[-1]+1); src=2*xl-1-j; p[y,j]=p[y,np.clip(src,0,None)]
lum=p.mean(-1)
# skyline: from the top, the first run of 5 rows clearly darker than the sky above it
sky=np.median(p[:10],0); top=np.median(lum[:10],0); dark=lum<top*.93-2; run=cv2.erode(dark.astype(np.uint8),np.ones((9,1),np.uint8),anchor=(0,0))>0; es=np.where(run.any(0),e[run.argmax(0)],-.08); es=cv2.medianBlur(np.repeat(es[None].astype(np.float32),5,0),5)[2]; bad=(b>-10.6)&(b<-3.1); es[bad]=np.interp(b[bad],b[~bad],es[~bad]); from scipy.ndimage import median_filter,gaussian_filter1d; es=gaussian_filter1d(median_filter(es,31),8); e0=-.085; print('skyline at',[(int(t),round(float(np.interp(t,b,es)),2)) for t in range(-18,17,2)])
L=Land(A,name); im=cv2.imread(f'{A}/{name}_land.webp'); H,W=im.shape[:2]; cols=np.arange(int(np.floor(-18/360*W)),int(36.2/360*W)+1); X=L.texels(H,W,cols); rg=np.hypot(X[...,0],X[...,1]); v=X-C; bt=np.degrees(np.arctan2(v[...,0],v[...,1])); et=np.degrees(np.arctan2(v[...,2]-0*rg,np.hypot(v[...,0],v[...,1]))); far=rg>3300
coast=far&((bt<=16.3)|(rg<12500)); em=np.where(coast,et,-9).max(0); em=cv2.dilate(em[None].astype(np.float32),np.ones((1,9),np.uint8)); em=cv2.GaussianBlur(cv2.copyMakeBorder(em,0,0,40,40,cv2.BORDER_REPLICATE),(0,0),6,sigmaY=.1)[:,40:-40][0]
bm=np.where(bt>16.25,32.5-bt,bt); si=np.interp(bm,b,es)-.03; mesh=np.broadcast_to(em,et.shape); land=(et>e0); ep=np.where(land,e0+(et-e0)*np.clip((si-e0)/np.maximum(mesh-e0,.05),.35,2.5),np.maximum(et,-.4)); ep=np.minimum(ep,np.where(land,np.maximum(si,e0+.004),9))
new=cv2.remap(p,((bm-b[0])/hb).astype(np.float32),((e[0]-ep)/he).astype(np.float32),cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# as bright as the app's own sky over it
sk=np.array([219.,186,157]); g=sk/np.median(p[:10,(b>-2)&(b<16)].reshape(-1,3),0); print('gain b g r',g.round(3)); new=np.clip(new*g,0,255)
old=im[:,cols%W].astype(np.float32); sm=lambda t:(lambda c:c*c*(3-2*c))(np.clip(t,0,1)); has=np.maximum(sm((bt+3.1)/1.2),sm((-10.7-bt)/.8)*sm((bt+17.6)/.8)); lnd=far&(et>e0+.01)
# the stretch behind the rock stack: the old painting in the new colours (mean and spread of the two where both are)
q=lnd&(bt>-2)&(bt<13); mo,so,mn,sn=old[q].mean(0),old[q].std(0),new[q].mean(0),new[q].std(0); print('old',mo.round(),so.round(),'new',mn.round(),sn.round()); oldc=np.clip((old-mo)*np.clip(sn/so,.7,1.8)+mn,0,255); edge=sm((bt+17.6)/.8)*sm((3-bt)/3); base=np.where(lnd[...,None],old*(1-edge[...,None])+oldc*edge[...,None],old)
w=(has*sm((rg-3300)/900)*sm((35.5-bt)/8)*np.where(bt>16.3,sm((13500-rg)/1500),1))[...,None]; w=np.where((~lnd)[...,None]&(bt[...,None]<14.3),0,w); out=base*(1-w)+new*w; im2=im.copy(); im2[:,cols%W]=np.clip(out.round(),0,255).astype(np.uint8)
def put(f,t,q): cv2.imwrite(f+'.new.webp',t,[cv2.IMWRITE_WEBP_QUALITY,q]); os.replace(f+'.new.webp',f)
if len(sys.argv)<4: put(f'{A}/{name}_land.webp',im2,90); s4=cv2.imread(f'{A}/{name}_land_4k.webp'); put(f'{A}/{name}_land_4k.webp',cv2.resize(im2,(s4.shape[1],s4.shape[0]),interpolation=cv2.INTER_AREA),88)
def show(t):          # as seen from the middle
    eb=np.arange(1.7,-.6,-1/60); O=np.zeros((len(eb),len(cols),3),np.uint8)
    for k_ in range(len(cols)): mm=np.maximum.accumulate(et[1500:,k_]); y=1500+np.searchsorted(mm,eb); ok=y<H; O[ok,k_]=t[y[ok].clip(0,H-1),cols[k_]%W]; O[~ok,k_]=sk
    return O
cv2.imwrite(sys.argv[2],cv2.resize(np.vstack([show(im),show(im2)]),None,fx=1.8,fy=3.6,interpolation=cv2.INTER_CUBIC),[1,90])
