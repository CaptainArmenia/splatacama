# straight pictures cut from the panorama for the single-photo depth model: wide ones for the shape, narrow ones for detail
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
S=sys.argv[1]; P=Pano('pirca2-09','~/datasets/pircas360/DJI_0175.JPG').load(); J=[]; T={}
def cut(n,b,e,fov,w,h):
    f=w/2/math.tan(math.radians(fov/2)); b,e=math.radians(b),math.radians(e); z=np.array([math.sin(b)*math.cos(e),math.cos(b)*math.cos(e),math.sin(e)]); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); R=np.stack([x,-np.cross(x,z),z]); X,Y=np.meshgrid((np.arange(w)+.5-w/2)/f,(np.arange(h)+.5-h/2)/f); D=np.stack([X,Y,np.ones_like(X)],-1)@R; im=P.look(D/np.linalg.norm(D,axis=-1,keepdims=True)); cv2.imwrite(f'{S}/mono/{n}.png',im); T[n]=dict(R=R.tolist(),f=f,w=w,h=h); J.append([f'{S}/mono/{n}.npz',f'{S}/mono/{n}.png','0,0,1,1'])
for k in range(10): cut(f'w{k:02d}',36*k,3,78,2016,1344)
for k in range(12): cut(f'n{k:02d}',(350+18*k)%360,7,46,2016,1344)
json.dump(J,open(f'{S}/mono/jobs.json','w')); json.dump(T,open(f'{S}/mono/tiles.json','w')); print(len(J),'pictures')
