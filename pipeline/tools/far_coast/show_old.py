"""show_old.py <out.jpg>   where the painted far land that went down behind the new layers still shows: every view as it is, and with those points sent far below; what differs is old land in sight"""
import sys, io, base64, numpy as np; sys.path[:0]=['tools/moving_sea','tools/far_coast']
import page as P, mesh as ME, cv2
from PIL import Image
from playwright.sync_api import sync_playwright
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'
a,b=ME.load('env2/app/pirca2-11_land_v3_land.bin'),ME.load(S+'land_v4.bin'); ch=np.abs(a['z']-b['z'])>.02; ch=np.hstack([ch,ch[:,:1]]); mask=base64.b64encode(ch.astype(np.uint8).tobytes()).decode()
EY=[(0,0),(0,20),(20,8),(-20,14),(-24,-6),(0,-22),(10,25)]; PART=[int(v) for v in (sys.argv[2] if len(sys.argv)>2 else '0/1').split('/')]; EY=EY[PART[0]::PART[1]]; HE=[5,12,21]; DI=[(-4,33),(33,33),(70,33)]
JS="""(m) => { const g = window.__trialScene.scene.getObjectByName('photo-land'); const at = g.children[0].geometry.attributes.position; const raw = Uint8Array.from(atob(m), c => c.charCodeAt(0)); if (raw.length !== at.count) return 'other size ' + raw.length + ' ' + at.count; window.__keep = at.array.slice(); window.__down = on => { for (let i = 0; i < raw.length; i++) if (raw[i]) at.array[i*3+1] = on ? 3000 : window.__keep[i*3+1]; at.needsUpdate = true }; return 'ok ' + raw.reduce((x, y) => x + y, 0) }"""
with sync_playwright() as p:
    br=P.browser(p); c=P.context(br,'computer',device_scale_factor=1); pg=P.open_scene(c,'http://localhost:3070','pirca2-11',''); print(pg.evaluate(JS,mask)); pg.evaluate("t => { window.__seaTime = t }",20.); got=[]
    print(pg.evaluate('''() => { const s = window.__trialScene.scene; const counts = {}; let hidden = 0; const inside = (o, n) => { while (o) { if (o.name === n) return true; o = o.parent } return false }; s.traverse(o => { if (!o.isMesh && !o.isPoints && !o.isLine && !o.isSprite) return; if (inside(o, 'photo-land') || inside(o, 'far-coast')) return; const k = (o.name || '-') + ':' + (o.material && o.material.type) + ':' + (o.material && o.material.side) + ':' + (o.parent && o.parent.name); counts[k] = (counts[k] || 0) + 1; if (/sky/i.test(k) || (o.material && o.material.side === 1)) return; o.visible = false; o.layers.disableAll(); hidden++ }); return JSON.stringify(counts).slice(0, 900) + ' hidden ' + hidden }'''))
    shot=lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert('RGB')).astype(int)
    for (e,n) in EY:
        for h in HE:
            if n<-20 and h<20: continue          # (under the slope there)
            for d,f in DI:
                r=np.radians(d); v=f" {e},{n},{h}>{e+500*np.sin(r):.1f},{n+500*np.cos(r):.1f},{h-500*np.tan(np.radians(4)):.1f}@{f}"; A,Z,F=P.view(v,{}); pg.evaluate("window.__down(false)"); pg.evaluate("([a,z,f]) => window.__trialView(a, z, f)",[A,Z,F]); pg.wait_for_timeout(260); x=shot(); pg.evaluate("window.__down(true)"); pg.evaluate("([a,z,f]) => window.__trialView(a, z, f)",[A,Z,F]); pg.wait_for_timeout(180); y=shot(); q=(np.abs(x-y).max(-1)>14)&(x[...,0]*1.3>x[...,2]);          # (blue: the sea's own last row)
                q[-40:]=False; got.append((int(q.sum()),v,x.astype(np.uint8),q))
    br.close()
got.sort(key=lambda t:-t[0]); print('views',len(got),'with old land in sight',sum(t[0]>15 for t in got)); R=[]
for n,v,x,q in got[:12]:
    if n<1: continue
    yy,xx=np.nonzero(q); l,c2=cv2.connectedComponents(q.astype(np.uint8)); cnt=np.bincount(c2.ravel())[1:]; k=1+int(cnt.argmax()); y2,x2=np.nonzero(c2==k); cy,cx=int(y2.mean()),int(x2.mean()); W,H=x.shape[1],x.shape[0]; deg=float(v.split('@')[1]); foc=H/2/np.tan(np.radians(deg/2)); e,nn,h=[float(s) for s in v.split('>')[0].split(',')]; t=[float(s) for s in v.split('>')[1].split('@')[0].split(',')]; mid=np.degrees(np.arctan2(t[0]-e,t[1]-nn)); print(n,'pixels; largest piece',int(cnt.max()),'at bearing',round(mid+np.degrees(np.arctan((cx-W/2)/foc)),1),'down',round(4+np.degrees(np.arctan((cy-H/2)/foc)),2),v)
    y0=min(max(cy-60,0),H-120); x0=min(max(cx-100,0),W-200); s=x[y0:y0+120,x0:x0+200].copy(); m=s.copy(); m[q[y0:y0+120,x0:x0+200]]=(255,0,255); R.append(np.hstack([cv2.resize(z,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST) for z in (s,m)]))
if R: o=np.vstack(R[:8]); Image.fromarray(o).save(sys.argv[1],quality=90); print(o.shape)
