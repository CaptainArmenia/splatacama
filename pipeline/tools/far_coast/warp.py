"""The sunlit pictures seen from the 360 photo's place: each pixel of the strip (level frame) goes out to the land and back to the picture"""
from true import *
from concurrent.futures import ThreadPoolExecutor
BOX=(-84.,100.,-2.4,4.2,40.)
def depth(box=BOX):
    f=S+'depth.npz'
    if os.path.exists(f) and tuple(np.load(f)['box'])==tuple(box): return np.load(f)['D']
    b,e=grid(*box); C=toL(V0); d=dirs(b,e); H,W=b.shape; D=hit(C,d.reshape(-1,3),lo=250,hi=14000,lift=2.).reshape(H,W)
    # over the data's own skyline: as far off as what lies right below; on the water: where the line of sight meets the sea
    for y in range(H-2,-1,-1): m=~np.isfinite(D[y]); D[y][m]=D[y+1][m]
    sea=(C[2]-SEA)/np.maximum(np.tan(np.radians(-e)),1e-9); sea=np.where(e<-.12,sea,np.nan); m=np.isfinite(sea)&((sea<D)|~np.isfinite(D)); D[m]=sea[m]; np.savez(f,D=D,box=box); return D
def see(n,box=BOX,D=None,add=None):          # picture n from there; add: a shift in strip degrees (across, up) put on first
    D=depth(box) if D is None else D; b,e=grid(*box); X=toF(toL(V0)+dirs(b,e)*D[...,None]); R,C,o,f=cam(n); im=cv2.imread(f); x,y=project(X-C,R,o); ok=np.isfinite(x)&(x>3)&(y>3)&(x<im.shape[1]-4)&(y<im.shape[0]-4)&np.isfinite(D); return cv2.remap(im,np.where(ok,x,-9).astype(np.float32),np.where(ok,y,-9).astype(np.float32),cv2.INTER_AREA if False else cv2.INTER_LINEAR),ok
if __name__=='__main__':
    D=depth(); print('distance',np.nanpercentile(D,[1,50,99]).round()); NS=sys.argv[1:] or ['0269','0268','0267','0265','0234','0233','0347','0348','0378','f041','f045','f049','f053','f057','f061']
    os.makedirs(S+'w',exist_ok=True)
    def one(n): q,ok=see(n,D=D); cv2.imwrite(S+f'w/{n}.png',np.dstack([q,(ok*255).astype(np.uint8)])); return n,ok.mean().round(3)
    with ThreadPoolExecutor(5) as ex: print(list(ex.map(one,NS)))
    b,e=grid(*BOX); P=np.zeros(b.shape+(4,),np.uint8)
    for n in ('T1','T2L','T2U','T3'): q,ok,_,_=true(n,b,e); k=ok&(P[...,3]==0); P[k,:3]=q[k]; P[k,3]=255
    cv2.imwrite(S+'w/pano.png',P)
