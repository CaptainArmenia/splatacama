"""reg2.py <work> [photo ...]   as reg.py, but each measured point is looked for only near where the first guess puts it"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2, json, time, os; from shore_lib import Shore; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial import cKDTree; from scipy.optimize import least_squares
W0=sys.argv[1]; cv2.setNumThreads(1); E=Shore('pirca2-05-c3'); F=np.load(W0+'/feat.npz'); X,D,I,SZ,Zc=F['X'].astype(float),F['D'],F['i'],F['s'],F['z']; at=[np.flatnonzero(I==i) for i in range(len(E.names))]; o=np.load(W0+'/../old5.npz',allow_pickle=True); n=[str(q) for q in o['names']]
CAM=[3722.18533,3722.23362,2640.,1485.,-.00186,.01837,-.00008,-.00049]; K0=np.array([[CAM[0],0,CAM[2]],[0,CAM[1],CAM[3]],[0,0,1.]]); dist=np.array(CAM[4:]); WW,HH=5280,2970
PT=np.array([(48,152,14.8),(51,135,7),(33,107,5),(21.7,55.6,14.9),(17,48,8.7),(19.5,46,7),(28,45,12),(35,40,10),(22,87,0),(30,72,3)],float)
def sees(i): x=(PT-o['C'][i])@o['R'][i].T; K=o['K']; w,h=o['wh']; z=np.maximum(x[:,2],.1); u,v=K[0,0]*x[:,0]/z+K[0,2],K[1,1]*x[:,1]/z+K[1,2]; return int(((x[:,2]>1)&(u>0)&(u<w)&(v>0)&(v<h)).sum())
pick=[k for k in range(len(n)) if (any(q in n[k] for q in sys.argv[2:]) if len(sys.argv)>2 else sees(k)>=1)]
def one(k):
    im=cv2.imread(os.path.expanduser('~/datasets/pircas2/Pirka 5/')+n[k],0); P=[];Q=[];J=[]; R0,C0=o['R'][k],o['C'][k]; ax=E.R[:,2]@R0[2]; c=[i for i in range(len(at)) if ax[i]>.3 and len(at[i])>50]
    for s in (2,4):
        g=cv2.resize(im,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); kp,d=cv2.SIFT_create(12000,contrastThreshold=.02).detectAndCompute(cv2.createCLAHE(2,(8,8)).apply(g),None); p=(np.array([q.pt for q in kp])+.5)*s; d=d.astype(np.float32); sz=np.array([q.size for q in kp])*s; tr=cKDTree(p)
        for i in c:
            q=X[at[i]]; x=(q-C0)@R0.T; ok=x[:,2]>1.5; u=x[:,0]/np.maximum(x[:,2],.1)*CAM[0]+CAM[2]; v=x[:,1]/np.maximum(x[:,2],.1)*CAM[0]+CAM[3]; ok&=(u>-60)&(u<WW+60)&(v>-60)&(v<HH+60); e=np.flatnonzero(ok)
            if len(e)<5: continue
            if len(e)>3000: e=e[np.random.default_rng(i).permutation(len(e))[:3000]]
            rad=CAM[0]*(.012+.6/x[e,2]).clip(0,.12); near=tr.query_ball_point(np.stack([u[e],v[e]],1),rad); zz=Zc[at[i]][e]; want=SZ[at[i]][e]*(zz/1446.4)/(x[e,2]/CAM[0])
            for a,l,ws in zip(e,near,want):
                if len(l)<1: continue
                l=np.array(l); l=l[(sz[l]>ws*.45)&(sz[l]<ws*2.2)]
                if len(l)<1: continue
                f=np.linalg.norm(d[l]-D[at[i][a]].astype(np.float32),axis=1); b=f.argmin(); far=np.linalg.norm(p[l]-p[l[b]],axis=1)>8*s/2; sec=f[far].min() if far.any() else 400.
                if f[b]<.8*min(sec,400.) and f[b]<300: P.append(q[a]); Q.append(p[l[b]]); J.append(i)
    if len(P)<12: return k,None,f'only {len(P)} matches'
    P,Q,J=np.array(P),np.array(Q),np.array(J); best=None; rv0=cv2.Rodrigues(R0)[0]; rng=np.random.default_rng(0)
    ok,r,t,inl=cv2.solvePnPRansac(P,Q,K0,dist,iterationsCount=30000,reprojectionError=12.,confidence=.99999,flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl)<10: return k,None,f'{len(P)} matches, no place'
    g=inl.ravel()
    for th in (12,9,7,6,6):
        r,t=cv2.solvePnPRefineLM(P[g],Q[g],K0,dist,r,t); e=np.linalg.norm(cv2.projectPoints(P,r,t,K0,dist)[0][:,0]-Q,axis=1); g=np.flatnonzero(e<th)
        if len(g)<8: return k,None,'fell apart'
    R=cv2.Rodrigues(r)[0]; C=-(R.T@t).ravel(); z=np.linalg.norm(P[g]-C,axis=1); q=Q[g]; return k,(R,C,P[g],Q[g],J[g]),f'{len(P)} matches, {len(g)} fit, median {np.median(e[g]):.1f} px of 5280, {len(set(J[g]))} photos, across {np.percentile(q[:,0],[2,98]).round(0)} down {np.percentile(q[:,1],[2,98]).round(0)}, distances {np.percentile(z,[0,50,95,100]).round(0)}, place {C.round(2)}, moved by {np.linalg.norm(C-C0):.2f} m, turned {np.degrees(np.arccos(np.clip((np.trace(R@R0.T)-1)/2,-1,1))):.2f} deg'
t0=time.time(); out={}
with ThreadPoolExecutor(6) as ex:
    for k,r,s in ex.map(one,pick): print(n[k][4:8],s,flush=True); out.update({k:r}) if r else None
ks=sorted(out); np.savez(W0+'/old_reg.npz',names=[n[k] for k in ks],R=np.array([out[k][0] for k in ks]),C=np.array([out[k][1] for k in ks]),cam=np.array(CAM),P=np.array([out[k][2] for k in ks]+[None],object),Q=np.array([out[k][3] for k in ks]+[None],object)); print(len(ks),'placed',round(time.time()-t0),'s')
