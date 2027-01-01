"""true.py: the 360 photo put right, as a strip in the level frame L seen from its own place: bearing across, height over the level upwards
Each stitched piece has its own turn, all are bent alike; the middle one is two shots, one over the other ('L' and 'U'), and half a degree between them is missing in the photo"""
from geo import *
D2=np.pi/180
# from, to (its own bearings), middle; a0 (across); c0, c1, c2 (up, by u = how far from the middle)
PIECES={'T0':(-90.,-66.02,-88.5,1.25,1.32,-.4965,0.),'T1':(-66.02,-20.05,-43.,1.17,.612,-.489,0.),'T2L':(-20.05,26.0,3.,.289,.174,-.147,.033),'T2U':(-20.05,26.0,3.,.289,.174,-.147,.033),'T3':(26.0,71.5,48.5,-.001,.607,.199,0.)}
cut=lambda bo:.65+.0281*(bo+8)          # the hidden seam in the middle piece: its own height by its own bearing
def bend(n,bo,eo):
    _,_,mid,a0,c0,c1,c2=PIECES[n]; u=(bo-mid)/22.5; up=c0+c1*u+c2*u**2-.079*u**2-.026*u**3
    if n=='T2U': up=up+.505+.0042*bo
    return (a0-.344*u+.044*u**2+.013*u**3)/np.cos(eo*D2),up
dirs=lambda b,e:np.stack([np.cos(e*D2)*np.sin(b*D2),np.cos(e*D2)*np.cos(b*D2),np.sin(e*D2)],-1); be=lambda d:(np.arctan2(d[...,0],d[...,1])/D2,np.arcsin(d[...,2]/np.linalg.norm(d,axis=-1))/D2)
def grid(b0,b1,e0,e1,ppd): return np.meshgrid(b0+(np.arange(int(round((b1-b0)*ppd)))+.5)/ppd,e1-(np.arange(int(round((e1-e0)*ppd)))+.5)/ppd)
def true(n,b,e,soft=0):          # piece n alone over those places of L: picture, where it has one, its own bearings and heights
    bt,et=be(toF(dirs(b,e))); bo,eo=bt.copy(),et.copy()
    for _ in range(6): x,y=bend(n,bo,eo); bo,eo=bt-x,et-y
    q=pano().look(dirs(bo,eo),soft); lo,hi=PIECES[n][:2]; ok=(bo>=lo)&(bo<hi)
    if n=='T2L': ok&=eo<cut(bo)-.04
    if n=='T2U': ok&=eo>cut(bo)+.04
    return q,ok,bo,eo
def skyline(b,lift=2,lo=250,hi=14000):          # the elevation data's, seen from the 360 photo's place
    C=toL(V0); t=np.exp(np.linspace(np.log(lo),np.log(hi),1600)); z=dem(C[0]+t[None]*np.sin(b*D2)[:,None],C[1]+t[None]*np.cos(b*D2)[:,None])+lift; land=z>SEA+1+lift-(t**2)/(2*RE); a=np.where(land,np.degrees(np.arctan2(z-C[2],t[None])),-9); return a.max(1),t[a.argmax(1)]
if __name__=='__main__':
    b0,b1,e0,e1,ppd=-84,76,-2.5,4,40; b,e=grid(b0,b1,e0,e1,ppd); H,W=b.shape; O=np.zeros((H,W,3),np.uint8); who=np.zeros((H,W),np.uint8)
    for i,n in enumerate(PIECES): q,ok,_,_=true(n,b,e); k=ok&(who==0); O[k]=q[k]; who[k]=i+1
    cv2.imwrite(S+'true.png',O); np.savez(S+'true.npz',who=who,box=(b0,b1,e0,e1,ppd)); a,_=skyline(b[0]); P=O.copy()
    for x in range(W):
        y=int((e1-a[x])*ppd)
        if 0<=y<H: P[y,x]=(0,255,255)
    P[int((e1+np.degrees(np.sqrt(2*(toL(V0)[2]-SEA)/RE)))*ppd),::3]=(0,0,255); R=[]
    for x0,x1 in ((-29,-3),(-5,21),(18,44),(40,66)): r=P[40:200,int((x0-b0)*ppd):int((x1-b0)*ppd)]; r=cv2.resize(r,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC); [cv2.putText(r,str(v),(int((v-x0)*60),12),0,.45,(0,0,255),1) for v in range(x0,x1,2)]; R+=[r,np.zeros((4,r.shape[1],3),np.uint8)]
    cv2.imwrite(S+'true_all.jpg',np.vstack(R),[1,92]); print(np.vstack(R).shape)
