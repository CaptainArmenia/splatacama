"""check_white.py <place> ...          of a shore of boulders: is as much of its water white as in the photos, and where? (check_photos.py knows beaches only)

It looks straight down on the page's sea at --many seconds spread over 14 waves, and lays the photos of place.json's "water" flat beside it, the tone of each evened out to the land's picture by the open water both show. Then, by metres from the shore or from a rock that stands in the water, and for the gravel: what share of the time a spot is white, how light it is on average, and how red (light: 1 is white). Only spots that move on the page and that 8 photos or more show. About a minute.
--box west,east,south,north   in metres; the place's whole box if not given       --px .5   metres a pixel       --many 28       --sheet <out.jpg>   the share of white, photos beside the page: where the two differ says more than any number       --base http://localhost:3070
--needs   by how readily a spot turns white as rocks_pictures.py wrote it: the share the page gives it, the one course.py promises, and what it should have been written as for the page to show that. "calmer" in place.json comes from that: what the app adds at the shore, and the white that the foam's shapes have of their own, are in no photo's count
--from 0086,0090 --surf west,east,south,north --clear west,east,south,north   for a site on a hill (far_sea.py), where nothing can be judged from straight above: how white the surf in that box is as seen from where these photos were taken, between the clear water of the second box (0) and dense foam (1), in the photo and on the page at 12 moments
"""
import argparse, io, os, sys
import cv2, numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))          # (place.py asks for tools/visitor.py)
import course
from page import browser, context, open_scene
from place import LIGHT, Grid, Place, linear

picture = lambda pg: linear(np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB")) / 255.).astype(np.float32)
numbers = lambda text: [float(v) for v in text.split(",")]
BANDS = [0, 1, 2, 3, 5, 8, 12, 20, 40]


def laid_flat(p, g):
    """Every photo of 'water' on that grid, as light, evened out to the land's picture. What it doesn't show, or only behind something, is nan"""
    lighter, paler = p.lighter(); out = []; water = lambda c: (c @ LIGHT < .16 + lighter) & (c @ LIGHT > .015) & (c.min(-1) / np.maximum(c.max(-1), 1e-6) < .42 + paler); its = water(g.land)
    for name in p.rocks["water"]:
        c, ok, _ = g.lay(name); ok &= ~g.behind(name); both = ok & its & water(c); c = c / ((np.median(c[both], 0) / np.median(g.land[both], 0)).clip(.5, 2) if both.sum() > 1500 else np.ones(3)); c[~ok] = np.nan; out.append(c.astype(np.float16))
    return np.stack(out)


def from_above(p, a):
    box = numbers(a.box) if a.box else p.rocks["box"]; g = Grid(p, box, a.px); H, W = g.E.shape; level = p.sea()[0]; seen = laid_flat(p, g).astype(np.float32); ok = np.isfinite(seen[..., 0]); period = p.rocks["waves"]["period"]; east, north = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2; up = 300.
    with sync_playwright() as pw:          # (from half a metre south of the middle: north is up then)
        b = browser(pw); pg = open_scene(context(b, viewport=dict(width=W, height=H), device_scale_factor=1), a.base, p.site); pg.evaluate("window.__trialScene.effects.setBirds(false)"); pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", [[east, north - .5, level + up], [east, north, level], 2 * float(np.degrees(np.arctan((box[3] - box[2]) / 2 / up)))]); page = []
        for k, t in enumerate(np.linspace(100, 100 + 14 * period, a.many, endpoint=False)): pg.evaluate("t => { window.__seaTime = t }", float(t)); pg.wait_for_timeout(350 if k else 2800); page.append(picture(pg))
        swapped = pg.evaluate("window.__seaSwapped"); print("the page's console:", pg.problems[:3] or "clean", f"shaders swapped: {swapped}" if os.environ.get("SHADER") else ""); b.close()
    page = np.stack(page); white = lambda c: (c @ LIGHT > .45) & (c[..., 2] < 2.2 * c[..., 0]); many = ok.sum(0); counts = (page[..., 0].std(0) > .01) & (many >= 8); seen = np.minimum(np.nan_to_num(seen), 1); of = lambda v: (v * ok).sum(0) / np.maximum(many, 1); photos, its = of(white(seen)), white(page).mean(0)
    far = np.minimum(g.field("shore"), g.field("rock")); gravel = p.gravel(g.E, g.N)[0] > -1.15; rows = [("all", counts), ("gravel", counts & gravel)] + [(f"{lo} to {hi} m", counts & ~gravel & (far >= lo) & (far < hi)) for lo, hi in zip(BANDS, BANDS[1:])]; light = (of(seen @ LIGHT), (page @ LIGHT).mean(0)); red = (of(seen[..., 0]), page[..., 0].mean(0))
    print(f"{p.site}: {len(ok)} photos, the page at {a.many} moments\nfrom shore or rock   share white       light             red              square metres\n                     photos   page    photos   page    photos   page")
    for name, m in rows:
        if m.sum() > 60: print(f"{name:>18}   " + "   ".join(f"{q[0][m].mean():6.3f} {q[1][m].mean():6.3f}" for q in ((photos, its), light, red)) + f"   {m.sum() * a.px ** 2:8.0f}")
    if a.sheet: pair = np.concatenate([np.where(counts, photos, 0), np.ones((H, 4)), np.where(counts, its, 0)], 1); cv2.imwrite(a.sheet, cv2.applyColorMap((pair * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)); print(a.sheet)
    if not a.needs: return
    k = p.rocks; course.use(**k.get("course", {}), period=period); r = np.load(p.at("rocks.npz")); px = (k["box"][1] - k["box"][0]) / r["needs"].shape[1]
    at = lambda q: cv2.remap(r[q].astype(np.float32), ((g.E - k["box"][0]) / px - .5).astype(np.float32), ((k["box"][3] - g.N) / px - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); needs = at("needs"); own = p.on_mesh(g.E, g.N, np.load(p.at("values.npz"))["sea"].reshape(p.mesh()["E"].shape + (4,))[..., 1].astype(float)) / 255
    for name, m in (("up to 2 m from shore or rock", far < 2), ("2 to 4 m", (far >= 2) & (far < 4)), ("over 4 m", far >= 4)):
        m = m & counts & ~gravel & (own < .05); got = []          # (where the land's own picture doesn't count)
        for lo in np.arange(-3, 1.6, .25):
            q = m & (needs >= lo) & (needs < lo + .25)
            if q.sum() > 80: got.append((needs[q].mean(), its[q].mean()))
        if len(got) < 3: continue
        z, page_ = np.array(got).T; rising = np.maximum.accumulate(page_) + np.arange(len(page_)) * 1e-6; print(name + "\n   written as   the page's share   the course's   should be written as")
        for zz, gg in got: promised = float(np.interp(zz, course._z, course._share)); better = float(np.interp(promised, rising, z)); print(f"   {zz:10.2f}   {gg:16.3f}   {promised:12.3f}   {better:12.2f} ({better - zz:+.2f})")


def from_photos(p, a):
    surf, clear = numbers(a.surf), numbers(a.clear); cam = p.cameras(); names = [str(n) for n in cam["names"]]; level, lean = p.sea(); W, H = 1440, 900; aim = np.array([(surf[0] + surf[1]) / 2, (surf[2] + surf[3]) / 2, level]); up = np.array([-lean[0], -lean[1], 1.]); got = []
    blue = lambda c: (c[..., 2] > 1.02 * c[..., 0]) & ((c[..., 2] > 1.12 * c[..., 0]) | (c[..., 0] > .45)) & (c.mean(-1) > .05)          # the sea, clear or white, and neither rock nor land
    def how_white(c, m, still): low = np.median(c[still][:, 0]); return float(np.clip((c[m][:, 0] - low - .03) / (.88 - low), 0, 1).mean()), float(low)
    with sync_playwright() as pw:
        b = browser(pw); pg = open_scene(context(b, device_scale_factor=1), a.base, p.site); print("how white the surf is: 0 as the clear water, 1 as dense foam")
        for number in a.photos.split(","):
            i = next(q for q, n in enumerate(names) if n[4:8] == number); R, C, (fx, fy, ox, oy, k1, k2, p1, p2) = cam["R"][i].astype(float), cam["C"][i].astype(float), cam["orig"][i].astype(float)
            ahead = (aim - C) / np.linalg.norm(aim - C); right = np.cross(ahead, [0, 0, 1.]); right /= np.linalg.norm(right); down = np.cross(ahead, right); corners = np.array([[q[x], q[y], level] for q in (surf, clear) for x in (0, 1) for y in (2, 3)]) - C; wide = np.abs(corners @ right / (corners @ ahead)).max() * H / W; high = np.abs(corners @ down / (corners @ ahead)).max(); fov = 2 * float(np.degrees(np.arctan(max(wide, high) * 1.05))); focal = H / 2 / np.tan(np.radians(fov) / 2)
            x, y = np.meshgrid((np.arange(W) + .5 - W / 2) / focal, (np.arange(H) + .5 - H / 2) / focal); ray = ahead + x[..., None] * right + y[..., None] * down; t = (level - C @ up) / np.minimum(ray @ up, -1e-5); E, N = C[0] + t * ray[..., 0], C[1] + t * ray[..., 1]; inside = lambda q: (ray @ up < -1e-4) & (E > q[0]) & (E < q[1]) & (N > q[2]) & (N < q[3])
            q = ray @ R.T; X, Y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]; r2 = X * X + Y * Y; g = 1 + k1 * r2 + k2 * r2 * r2; im = np.asarray(Image.open(f"{p.photos}/{names[i]}").convert("RGB")); u, v = fx * (X * g + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X)) + ox, fy * (Y * g + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y) + oy; ok = (q[..., 2] > 0) & (u > 1) & (v > 1) & (u < im.shape[1] - 2) & (v < im.shape[0] - 2); photo = linear(cv2.remap(im, (u - .5).astype(np.float32), (v - .5).astype(np.float32), cv2.INTER_LINEAR) / 255.)
            pg.evaluate("([a, z, f]) => window.__trialView(a, z, f)", [list(C), list(aim), fov]); page = []
            for k in range(12): pg.evaluate("t => { window.__seaTime = t }", 100. + 3 * k); pg.wait_for_timeout(350 if k else 2600); page.append(picture(pg))
            always = blue(photo) & np.all([blue(z) for z in page], 0) & ok; m, still = always & inside(surf), always & inside(clear)
            if min(m.sum(), still.sum()) < 400: print(f"{number}: the two show too little of the same sea ({m.sum()} and {still.sum()} pixels)"); continue
            one, low = how_white(photo, m, still); all_ = [how_white(z, m, still) for z in page]; share = [z[0] for z in all_]; got.append((one, np.mean(share))); print(f"{number}: photo {one:.3f}   page {np.mean(share):.3f}, from {min(share):.3f} to {max(share):.3f}   (red of the clear water {low:.2f} and {all_[0][1]:.2f}; {m.sum()} pixels)", flush=True)
        if got: print("all: photos %.3f   page %.3f" % tuple(np.mean(got, 0)))
        b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("place"); ap.add_argument("--base", default="http://localhost:3070"); ap.add_argument("--box"); ap.add_argument("--px", type=float, default=.5); ap.add_argument("--many", type=int, default=28); ap.add_argument("--sheet"); ap.add_argument("--needs", action="store_true"); ap.add_argument("--from", dest="photos"); ap.add_argument("--surf"); ap.add_argument("--clear"); a = ap.parse_args(); (from_photos if a.photos else from_above)(Place(a.place), a)
