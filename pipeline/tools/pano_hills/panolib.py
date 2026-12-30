import json, os, sys, math; import numpy as np, cv2
sys.path.insert(0,'tools')
class Pano:
    """A registered 360 photo in the site's own frame (metres east, north, up from the middle, turned level), from its entry in landmarks.json."""
    def __init__(s, site, file, app='~/repos/splatacama-cliff'):
        d=json.load(open(os.path.expanduser(app)+'/src/data/landmarks.json')); d=d if isinstance(d,list) else d['landmarks']; e=next(q for q in d if q['id']==site); p=e['pano']; h=math.radians(e['heading']); V=np.array([[math.cos(h),0,math.sin(h)],[0,1,0],[-math.sin(h),0,math.cos(h)]])@np.array([[1,0,0],[0,0,-1],[0,1,0.]]); s.C=V.T@(np.array(p['position'])*e['metersPerUnit'])
        x,y,z,w=p['quaternion']; Q=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]); s.M=V.T@Q; s.file=os.path.expanduser(file)
    def load(s): s.im=cv2.imread(s.file); s.H,s.W=s.im.shape[:2]; return s
    def pix(s,d):          # directions (east, north, up) to pixels
        q=d@s.M; lon=np.arctan2(q[...,0],-q[...,2])/(2*np.pi); lat=np.arcsin(np.clip(q[...,1]/np.linalg.norm(q,axis=-1),-1,1))/np.pi; return (lon+.5)*s.W-.5,(.5-lat)*s.H-.5
    def look(s,d,soft=0):
        u,v=s.pix(d); im=cv2.GaussianBlur(s.im,(0,0),soft) if soft else s.im; return cv2.remap(im,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def rays(b0,b1,e0,e1,ppd):
    b,z=np.meshgrid(np.radians(np.arange(b0,b1,1/ppd)+.5/ppd),np.radians(np.arange(e1,e0,-1/ppd)-.5/ppd)); return np.stack([np.cos(z)*np.sin(b),np.cos(z)*np.cos(b),np.sin(z)],-1)
def marks(o,b0,e1,ppd,step=10,up=5):
    h,w=o.shape[:2]
    for g in range(int(np.ceil(b0/step)*step),int(b0+w/ppd)+1,step): x=int((g-b0)*ppd); cv2.line(o,(x,0),(x,12),(0,0,255),2); [cv2.putText(o,str(g%360),(x+3,24),0,.55,c,t) for c,t in (((0,0,0),3),((255,255,255),1))]
    for g in range(int(np.ceil((e1-h/ppd)/up)*up),int(e1)+1,up): y=int((e1-g)*ppd); cv2.line(o,(0,y),(12,y),(0,0,255),2); cv2.putText(o,str(g),(16,y+5),0,.45,(0,0,255),1)
    return o
