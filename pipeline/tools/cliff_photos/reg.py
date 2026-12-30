"""reg.py <work> [photo ...]   where the older flight's photos stand in the scene's frame: their points matched with the measured ones (feat.npz), six numbers each; a first guess from old5.npz"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2, json, time, os; from shore_lib import Shore; from concurrent.futures import ThreadPoolExecutor
W0=sys.argv[1]; cv2.setNumThreads(1); E=Shore('pirca2-05-c3'); F=np.load(W0+'/feat.npz'); X,D,I=F['X'].astype(float),F['D'],F['i']; at=[np.flatnonzero(I==i) for i in range(len(E.names))]; o=np.load(W0+'/../old5.npz',allow_pickle=True); n=[str(q) for q in o['names']]
CAM=[3722.18533,3722.23362,2640.,1485.,-.00186,.01837,-.00008,-.00049]; k1=CAM[4:]; K0=np.array([[CAM[0],0,CAM[2]],[0,CAM[1],CAM[3]],[0,0,1.]]); dist=np.array(k1)
PT=np.array([(48,152,14.8),(51,135,7),(33,107,5),(21.7,55.6,14.9),(17,48,8.7),(19.5,46,7),(28,45,12),(35,40,10),(22,87,0),(30,72,3)],float)
def sees(i):
    x=(PT-o['C'][i])@o['R'][i].T; K=o['K']; w,h=o['wh']; z=np.maximum(x[:,2],.1); u,v=K[0,0]*x[:,0]/z+K[0,2],K[1,1]*x[:,1]/z+K[1,2]; return int(((x[:,2]>1)&(u>0)&(u<w)&(v>0)&(v<h)).sum())
pick=[k for k in range(len(n)) if (any(q in n[k] for q in sys.argv[2:]) if len(sys.argv)>2 else sees(k)>=1)]; print(len(pick),'photos to place')
def one(k):
    im=cv2.imread(os.path.expanduser('~/datasets/pircas2/Pirka 5/')+n[k],0); s=2; im=cv2.resize(im,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); kp,d=cv2.SIFT_create(12000,contrastThreshold=.02).detectAndCompute(cv2.createCLAHE(2,(8,8)).apply(im),None); p=(np.array([q.pt for q in kp])+.5)*s; m=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48)); d=d.astype(np.float32)
    ax=E.R[:,2]@o['R'][k][2]; far=np.linalg.norm(E.C-o['C'][k],axis=1); c=[i for i in np.argsort(-ax+far/60) if ax[i]>.35 and len(at[i])>50][:26]; P=[];Q=[];J=[]
    for i in c:
        for a in m.knnMatch(D[at[i]].astype(np.float32),d,k=2):
            if len(a)==2 and a[0].distance<.78*a[1].distance: P.append(X[at[i][a[0].queryIdx]]); Q.append(p[a[0].trainIdx]); J.append(i)
    if len(P)<12: return k,None,f'only {len(P)} matches'
    P,Q,J=np.array(P),np.array(Q),np.array(J); ok,r,t,inl=cv2.solvePnPRansac(P,Q,K0,dist,iterationsCount=20000,reprojectionError=9.,confidence=.9999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl)<10: return k,None,f'{len(P)} matches, no place'
    g=inl.ravel()
    for th in (9,6,5):
        r,t=cv2.solvePnPRefineLM(P[g],Q[g],K0,dist,r,t); e=np.linalg.norm(cv2.projectPoints(P,r,t,K0,dist)[0][:,0]-Q,axis=1); g=np.flatnonzero(e<th)
        if len(g)<8: return k,None,'fell apart'
    R=cv2.Rodrigues(r)[0]; C=-(R.T@t).ravel(); z=np.linalg.norm(P[g]-C,axis=1); return k,(R,C,P[g],Q[g],J[g]),f'{len(P)} matches, {len(g)} fit, median {np.median(e[g]):.1f} px of 5280, {len(set(J[g]))} photos, distances {np.percentile(z,[0,50,95,100]).round(0)}, place {C.round(2)}, moved by {np.linalg.norm(C-o["C"][k]):.2f} m, turned {np.degrees(np.arccos(np.clip((np.trace(R@o["R"][k].T)-1)/2,-1,1))):.2f} deg'
t0=time.time(); out={}
with ThreadPoolExecutor(6) as ex:
    for k,r,s in ex.map(one,pick): print(n[k][4:8],s,flush=True); out.update({k:r}) if r else None
ks=sorted(out); np.savez(W0+'/old_reg.npz',names=[n[k] for k in ks],R=np.array([out[k][0] for k in ks]),C=np.array([out[k][1] for k in ks]),cam=np.array(CAM),P=np.array([out[k][2] for k in ks]+[None],object),Q=np.array([out[k][3] for k in ks]+[None],object)); print(len(ks),'placed',round(time.time()-t0),'s')
