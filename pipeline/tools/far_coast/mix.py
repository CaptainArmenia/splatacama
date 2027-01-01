"""The far coast in sunlight as one strip: photos first, the video where no photo looks, all in the scene's own light. Writes w/sun.png (colour, 255 where known) and sun.npz (who)"""
from true import *
from concurrent.futures import ThreadPoolExecutor
BOX=(-84.,100.,-2.4,4.2,40.); PX=40; T=np.load('env2/pirca2-11-c3/tone.npz')['gain']; lin=lambda v:np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4); enc=lambda v:np.where(v<=.0031308,v*12.92,1.055*np.maximum(v,0)**(1/2.4)-.055)
X=lambda b:int(round((b-BOX[0])*PX)); Y=lambda e:int(round((BOX[3]-e)*PX))
def load(n):
    p=cv2.imread(S+f'w/{n}.png',-1); m=cv2.erode((p[...,3]>0).astype(np.uint8),np.ones((5,5),np.uint8))>0; a=lin(p[...,:3]/255.).astype(np.float32)
    if n[0]!='f' and n!='pano': a*=T[NAMES.index(n)][::-1].astype(np.float32)
    return a,m
def shift(a,b,m,win=49):          # how far b lies off a, per pixel (dense flow on local contrast)
    g=lambda q:(lambda l:np.clip((l-cv2.GaussianBlur(l,(0,0),12))/(np.sqrt(cv2.GaussianBlur((l-cv2.GaussianBlur(l,(0,0),12))**2,(0,0),16))+.01)*40+128,0,255).astype(np.uint8))(np.log(np.maximum(q,1e-3)).mean(-1).astype(np.float32))
    A,B=g(a),g(b); A[~m]=128; B[~m]=128; d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setFinestScale(0); f=d.calc(A,B,None); w=cv2.GaussianBlur(m.astype(np.float32),(0,0),win/4)+1e-3; return np.dstack([cv2.GaussianBlur(cv2.medianBlur(f[...,i],5)*m,(0,0),win/4)/w for i in (0,1)]).astype(np.float32)
def put(b,f): h,w=f.shape[:2]; x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); return cv2.remap(b,x+f[...,0],y+f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
if __name__=='__main__':
    P={n:load(n) for n in ['0269','0268','0267','0265','0234','0233','0347','0378','f041','f045','f049','f053','f057','f061']}
    # how well do the photos agree in light where they overlap?
    for a,b in (('0234','0269'),('0234','0267'),('0234','0265'),('0234','0233'),('0234','0347'),('0234','f049')):
        A,ma=P[a]; B,mb=P[b]; m=ma&mb; m[:, :X(36)]=False; m[:,X(66):]=False; m[Y(-1.0):]=False; m[:Y(2.2)]=False; f=shift(A,B,m); print(a,b,'px both',int(m.sum()),'shift px',np.percentile(np.abs(f[m]),[50,95]).round(2),'ratio in light (b,g,r)',[np.median(A[m][:,k]/np.maximum(B[m][:,k],1e-3)).round(3) for k in range(3)])
