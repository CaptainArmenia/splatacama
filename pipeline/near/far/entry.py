"""entry.py <trial app's landmarks.json> <landmarks.json to publish> <site>=<version> ... [--dry]
Puts scenes that were shown under a trial name (pirca2-10_land_s3) into the landmarks.json that will be published, under their final name (=v3): what the trial's entry says, with the names changed and nothing else. Refuses when the two entries differ in anything but the scene's own files, the numbers that say how its land file is read (photos, rows, rise), how far out its picture from above is a satellite's (aboveFar), the switch
`plainBlur` and the order. Before it: tools/name_version.py and near/pack3.sh; after it: near/far/upfiles.sh with J=<that landmarks.json>."""
import json, os, re, sys
J = [q for q in sys.argv[1:] if not q.startswith("--")]; src, dst = J[:2]; A, t = json.load(open(src)), open(dst).read(); B = json.loads(t); L = lambda d: d if isinstance(d, list) else d["landmarks"]; pick = lambda d, s: next(q for q in L(d) if q["id"] == s)
form = next((dict(indent=i) for i in (1, 2, 4) if json.dumps(B, ensure_ascii=False, indent=i) == t.rstrip("\n")), None)
if form is None: sys.exit("the file isn't written as json.dumps would: its layout would change")
def flat(o, p=""):
    if isinstance(o, dict): return {k: v for q in o for k, v in flat(o[q], f"{p}.{q}").items()}
    if isinstance(o, list): return {k: v for i, q in enumerate(o) for k, v in flat(q, f"{p}[{i}]").items()}
    return {p: o}
for q in J[2:]:
    site, new = q.split("="); a, b = pick(A, site), pick(B, site); assert re.fullmatch(r"v\d+", new); old = re.fullmatch(rf"{re.escape(site)}_land_(\w+)\.psplat", a["gsplatUrl"])[1]; out = json.loads(json.dumps(a).replace(f"{site}_land_{old}.", f"{site}_land_{new}.").replace(f"{site}_land_{old}_", f"{site}_land_{new}_")); fa, fb = flat(out), flat(b); d = sorted(k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k))
    LAND = {f".environment.land.{k}" for k in ("rise", "columns", "rows", "inner", "near", "far", "photos", "evenRows", "middle.metres", "aboveFar")}; odd = [k for k in d if k not in LAND | {".plainBlur"} and not str(fa.get(k)).startswith(f"{site}_land_{new}")]
    if odd: sys.exit(f"{site}: differs in more than its files: {[(k, fb.get(k), fa.get(k)) for k in odd][:6]}")
    keep = {k: out[k] for k in b if k in out}; keep.update({k: v for k, v in out.items() if k not in keep}); b.clear(); b.update(keep)
    print(f"{site}: {old} -> {new}, {len(d)} fields: " + ", ".join(k.strip(".") for k in d))
if "--dry" not in sys.argv: open(dst + ".new", "w").write(json.dumps(B, ensure_ascii=False, **form) + ("\n" if t.endswith("\n") else "")); os.replace(dst + ".new", dst)
