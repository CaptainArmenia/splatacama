"""pair.py <site> <scene> <out.jpg> <photo index>:<x0,y0,x1,y1 in the photo, shares of its width and height> ...   [VER=v3 SPLAT=v3 LIGHT=1]   a crop of a photo and the page from the same place, looking the same way, at the photo's sharpness.
The page is the trial app (port 3060) with the given version's files."""
import sys, os, io, re, threading, http.server; sys.path.insert(0,'tools'); import cv2, numpy as np; from PIL import Image; from playwright.sync_api import sync_playwright
from surround_views import page, FOV
site,scene,out,*V=sys.argv[1:]; W0=os.path.expanduser('~/datasets/pircas-work'); app=f'{W0}/env2/app'; ver=os.environ.get('VER','v2'); sp=os.environ.get('SPLAT',ver); light='_light' if os.environ.get('LIGHT') else ''
B=re.findall(rf'"gsplatUrl": "{site}_land_(v[0-9]+)\.p?splat"',open(os.path.expanduser('~/repos/splatacama-surroundings/src/data/landmarks.json')).read())[-1]
swap={f.replace(f'_land_{ver}',f'_land_{B}'):f'{app}/{f}' for f in os.listdir(app) if f.startswith(f'{site}_land_{ver}_') and not f.endswith(('.json','.splat','.psplat'))}; swap[f'{site}_land_{B}.splat']=f'{app}/{site}_land_{sp}{light}.splat'
c=np.load(f'env2/{scene}/cameras.npz',allow_pickle=True); R,C=c['R'].astype(float),c['C'].astype(float); PH=str(c['photos']); W,H=1600,1200; S=2.0; F=H*S/2/np.tan(np.radians(FOV/2)); rows=[]
class Q(http.server.BaseHTTPRequestHandler):
    def do_GET(s): f=F_[int(s.path[1:])]; b=open(f,'rb').read(); s.send_response(200); s.send_header('Access-Control-Allow-Origin','*'); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s,*a): pass
F_=list(swap.values()); srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),Q); threading.Thread(target=srv.serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"]); pg=b.new_page(viewport=dict(width=W,height=H),device_scale_factor=S)
    for k,q in enumerate(swap): pg.route(f"**/{q}",lambda r,q_=None,k=k: r.continue_(url=f"http://127.0.0.1:{srv.server_port}/{k}"))
    pg.goto(f"http://localhost:3060/scene/{site}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')",timeout=90000); pg.wait_for_timeout(1500)
    for _ in range(200):
        if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }")
    for v in V:
        i,box=v.split(':'); i=int(i); x0,y0,x1,y1=map(float,box.split(',')); im=cv2.imread(os.path.join(PH,str(c['names'][i]))); h,w=im.shape[:2]; fx,fy,ox,oy,k1,k2,p1,p2=c['orig'][i]
        # the photo's pixels wanted, as rays, seen by the page's level camera that looks the photo's way
        look=R[i][2]; f=look/np.linalg.norm(look); right=np.cross(f,[0,0,1.]); right/=np.linalg.norm(right); M=np.stack([right,np.cross(f,right),f]); corners=np.array([[(x*w-ox)/fx,(y*h-oy)/fy,1] for x in (x0,x1) for y in (y0,y1)])@R[i]@M.T; u=corners[:,0]/corners[:,2]*F+W*S/2; z=corners[:,1]/corners[:,2]*F+H*S/2; a0,b0,a1,b1=int(max(u.min(),0)),int(max(z.min(),0)),int(min(u.max(),W*S)),int(min(z.max(),H*S))
        pg.evaluate("([a, b]) => window.__trialView(a, b)",[C[i].tolist(),(C[i]+20*f).tolist()]); pg.wait_for_timeout(1500); shot=np.array(Image.open(io.BytesIO(pg.screenshot())).convert('RGB'))[b0:b1,a0:a1,::-1]
        X,Y=np.meshgrid(np.arange(a0,a1)+.5-W*S/2,np.arange(b0,b1)+.5-H*S/2); d=np.stack([X/F,Y/F,np.ones_like(X)],-1)@M@R[i].T; x,y=d[...,0]/d[...,2],d[...,1]/d[...,2]; q=x*x+y*y; rad=1+k1*q+k2*q*q; uu=fx*(x*rad+2*p1*x*y+p2*(q+2*x*x))+ox; vv=fy*(y*rad+p1*(q+2*y*y)+2*p2*x*y)+oy; ph=cv2.remap(im,uu.astype(np.float32),vv.astype(np.float32),cv2.INTER_AREA)
        cv2.putText(ph,f'photo {i}',(8,24),0,.7,(0,0,255),2); rows.append(np.hstack([ph,np.full((ph.shape[0],6,3),255,np.uint8),shot]) if ph.shape[0]>ph.shape[1]*.5 else np.vstack([ph,np.full((6,ph.shape[1],3),255,np.uint8),shot]))
    b.close()
wd=int(os.environ.get('WIDTH','1800')); rows=[cv2.resize(r,(wd,int(r.shape[0]*wd/r.shape[1])),interpolation=cv2.INTER_AREA) for r in rows]; cv2.imwrite(out,np.vstack(rows),[1,90]); print(out,[r.shape for r in rows])
