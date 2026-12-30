"""zoom.py <site> <out.jpg> "<e,n,u>e,n,u>@x0,y0,x1,y1" ...   [VER=v3 SPLAT=v3 LIGHT=1 Z=3]   parts of the page's view (1280 x 720, 50 degrees high; shares of width and height), Z times as fine. Trial app on 3060."""
import sys, os, io, re, threading, http.server; import cv2, numpy as np; from PIL import Image; from playwright.sync_api import sync_playwright
site,out,*V=sys.argv[1:]; W0=os.path.expanduser('~/datasets/pircas-work'); app=f'{W0}/env2/app'; Z=float(os.environ.get('Z','3')); T=[]
B=re.findall(rf'"gsplatUrl": "{site}_land_(v[0-9]+)\.p?splat"',open(os.path.expanduser('~/repos/splatacama-surroundings/src/data/landmarks.json')).read())[-1]; light='_light' if os.environ.get('LIGHT') else ''
with sync_playwright() as p:
    b=p.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
    for ver in os.environ.get('VER','v2').split(','):
        ver,sp=(ver.split('+')+[ver])[:2]; swap={f.replace(f'_land_{ver}',f'_land_{B}'):f'{app}/{f}' for f in os.listdir(app) if f.startswith(f'{site}_land_{ver}_') and not f.endswith(('.json','.splat','.psplat'))}; swap[f'{site}_land_{B}.splat']=f'{app}/{site}_land_{sp}{light}.splat'; F_=list(swap.values())
        class Q(http.server.BaseHTTPRequestHandler):
            files=F_
            def do_GET(s): d=open(s.files[int(s.path[1:])],'rb').read(); s.send_response(200); s.send_header('Access-Control-Allow-Origin','*'); s.send_header('Content-Length',str(len(d))); s.end_headers(); s.wfile.write(d)
            def log_message(s,*a): pass
        srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),Q); threading.Thread(target=srv.serve_forever,daemon=True).start(); pg=b.new_page(viewport=dict(width=1280,height=720),device_scale_factor=Z)
        for k,q in enumerate(swap): pg.route(f"**/{q}",lambda r,q_=None,k=k,port=srv.server_port: r.continue_(url=f"http://127.0.0.1:{port}/{k}"))
        pg.goto(f"http://localhost:3060/scene/{site}"); pg.wait_for_function("window.__trialView && document.querySelector('canvas')",timeout=90000); pg.wait_for_timeout(1500)
        for _ in range(200):
            if not pg.locator("text=/Cargando|Procesando|Preparando|Descargando/").count(): break
            pg.wait_for_timeout(250)
        pg.wait_for_timeout(1500); pg.add_style_tag(content="[data-gsplat-container] ~ *, .glass, header, nav, aside, nextjs-portal { opacity: 0 !important }"); row=[]
        for v in V:
            v,c=v.split('@'); a_,t_=v.split('>'); f=lambda q:[float(x) for x in q.split(',')]; pg.evaluate("([a, b]) => window.__trialView(a, b)",[f(a_),f(t_)]); pg.wait_for_timeout(1800); im=np.array(Image.open(io.BytesIO(pg.screenshot())).convert('RGB'))[...,::-1]; h,w=im.shape[:2]; x0,y0,x1,y1=f(c); q=im[int(y0*h):int(y1*h),int(x0*w):int(x1*w)].copy(); cv2.putText(q,ver,(8,28),0,.9,(0,0,255),2); row.append(q)
        T.append(row); pg.close()
    b.close()
R=[np.vstack([T[k][i] for k in range(len(T))]) if T[0][i].shape[1]>1.4*T[0][i].shape[0] else np.hstack([T[k][i] for k in range(len(T))]) for i in range(len(V))]; m=max(r.shape[1] for r in R); cv2.imwrite(out,np.vstack([cv2.copyMakeBorder(r,0,8,0,m-r.shape[1],cv2.BORDER_CONSTANT) for r in R]),[1,88]); print(out,[r.shape for r in R])
