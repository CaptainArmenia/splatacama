# the scene drawn straight from above, and the bushes the drone measured cut out of it, each with all its splats: what stands on ground that no photo shows is made of these.   top.py <hill dir> <scene's whole file without the hill>
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor, time
from scipy.ndimage import gaussian_filter, minimum_filter, label, find_objects, binary_dilation, binary_closing, binary_opening, median_filter, distance_transform_edt
PX=.03125; X0,X1,Y0,Y1=-64.,64.,-44.,64.          # metres; rows from north to south, as in ortho.npz
def above(g,keep=None,x0=X0,x1=X1,y0=Y0,y1=Y1,px=PX,up=50000.):          # colour, how closed, height of what shows
    W,H=int(round((x1-x0)/px)),int(round((y1-y0)/px)); eye=np.array([(x0+x1)/2,(y0+y1)/2,up]); Rc=np.array([[1.,0,0],[0,-1.,0],[0,0,-1.]]); im,T,d,_,_,_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],np.ones(len(g['enu']),bool) if keep is None else keep,Rc,-Rc@eye,up/px,W/2,H/2,W,H,.3,.0); a=1-T; return im/np.maximum(a,1e-3)[...,None],a,up-d/np.maximum(a,1e-3)
if __name__=='__main__':
    S,src=sys.argv[1:3]; t0=time.time(); g=visitor.load('pirca2-09-b',src); e=g['enu']; im,a,z=above(g); np.savez(S+'/top.npz',im=im.clip(0,255).astype(np.uint8),a=(a*255).astype(np.uint8),z=z.astype(np.float32)); H,W=a.shape; print(f'{W} x {H} from above, {time.time()-t0:.0f} s'); cv2.imwrite(S+'/top.jpg',cv2.resize(im.clip(0,255).astype(np.uint8)[...,::-1],None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA),[1,90])
