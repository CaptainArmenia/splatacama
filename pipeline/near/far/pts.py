"""pts.py <points.npz> <out.jpg> "<e,n,u>e,n,u>[@x0,y0,x1,y1]" ...   measured points as discs from a visitor's place (50 degrees high, or the part of it given), in their colours; below, the filled ones (firm = False) in orange"""
import sys, numpy as np, cv2, numba as nb
f,out,*V=sys.argv[1:]; z=np.load(f); p,s,k=z['p'].astype(float),z['s'].astype(float),z['k'].astype(np.float32); firm=z['firm'] if 'firm' in z.files else np.ones(len(p),bool); W,H=1600,900; F=H/2/np.tan(np.radians(25)); R=[]
@nb.njit(cache=True)
def draw(q,s,k,F,W,H,cx,cy):
    d=np.full((H,W),1e9,np.float32); o=np.full((H,W,3),200,np.float32)
    for i in range(len(q)):
        if q[i,2]<1: continue
        u=q[i,0]/q[i,2]*F+cx; v=q[i,1]/q[i,2]*F+cy; r=max(.85*s[i]/q[i,2]*F,.6)
        for b in range(max(int(v-r),0),min(int(v+r)+1,H)):
            for a in range(max(int(u-r),0),min(int(u+r)+1,W)):
                if q[i,2]<d[b,a]: d[b,a]=q[i,2]; o[b,a]=k[i]
    return o
for v in V:
    v,c=(v.split("@")+["0,0,1,1"])[:2]; x0,y0,x1,y1=(float(x) for x in c.split(",")); Z=1/(x1-x0); w_,h_=1600,int(900*(y1-y0)*Z); cx,cy=(.5-x0)*1600*Z,(.5-y0)*900*Z
    a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); w=b-a; w/=np.linalg.norm(w); r=np.cross(w,[0,0,1.]); r/=np.linalg.norm(r); q=(p-a)@np.stack([r,-np.cross(r,w),w]).T
    c2=np.where(firm[:,None],k,np.array([255,120,0],np.float32)); R+=[draw(q,s,k,F*Z,w_,h_,cx,cy),draw(q,s,c2.astype(np.float32),F*Z,w_,h_,cx,cy)]
cv2.imwrite(out,np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)])[...,::-1].clip(0,255),[1,88])
