"""export_scripts.py <repository>/pipeline [--check]   copies the scripts that build the scenes into the app's public repository, so that they have a history and exist in more than one place

Which: every tool the documentation describes (the lists in tool_docs.py), all helpers in near/far/, the folders open_face, cliff_photos, pano_hills, moving_sea and far_coast, whatever those call, and the changes made to the trainer's source (*.patch).
Not copied: photos, measurements, models, the scenes' settings (scenes.json), the working ledger, other people's code (tools/ext, tools/dap, ...), keys, and older scripts nothing uses any more.

The originals in the pipeline folder are the ones that run. Change those, then run this and commit. It copies byte for byte, takes away what it copied earlier and is gone now, and leaves the folder's own README.md alone.
It writes nothing at all if a script holds a home folder's name, an e-mail address, something like a key, or a word of the private list (~/.config/splatacama/private_words.txt, one regular expression a line).
--check: only says what would change (exit code 1 if anything would).
"""
import ast, os, pathlib, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tool_docs as D
R, T, F = D.T.parent, D.T, D.F; CODE = (".py", ".sh", ".mjs", ".js", ".swift", ".c", ".metal"); LIST = "FILES.txt"
PATCHES = [T / "ext/msplat_additions.patch"]


def code(p):          # a script without what it says about itself: only what it calls counts
    t = p.read_text(errors="replace")
    if p.suffix != ".py": return "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#"))
    m = ast.parse(t)
    for n in ast.walk(m):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str): n.body[0].value.value = ""
    return ast.unparse(m)


def files():
    have = {p for g in D.GROUPS for p in ((F / n[4:] if n.startswith("far/") else T / n) for n in g[3]) if p.exists()} | {p for p in F.glob("*") if p.suffix in (".py", ".sh")}
    have |= {p for d, _ in D.FOLDERS for p in (T / d).glob("*") if p.suffix in CODE + (".md",)} | {p for p in PATCHES if p.exists()}; names = {}
    for d in (T, F, R / "near", R / "near/two", *(T / d for d, _ in D.FOLDERS)):
        for p in d.glob("*"):
            if p.suffix in CODE: names.setdefault(p.name, []).append(p)
    seen = set()
    while have - seen:
        for p in sorted(have - seen):
            seen.add(p)
            if p.suffix not in CODE: continue
            t = code(p); refs = set(re.findall(r"([\w\-]+\.(?:py|sh|mjs|js))\b", t)) | {m + ".py" for m in re.findall(r"^\s*(?:from|import)\s+(\w+)", t, re.M)} | {q.strip().split(" ")[0] + ".py" for m in re.findall(r"^\s*import\s+(.+)$", t, re.M) for q in m.split(",")}
            for q in (q for r in refs for q in names.get(r, [])):
                if q not in have and not (len(names[q.name]) > 1 and any(z in have for z in names[q.name])): have.add(q)
    return sorted(have)


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"): sys.exit(__doc__)
    out = pathlib.Path(sys.argv[1]).expanduser(); dry = "--check" in sys.argv; L = files(); bad = []
    if out.name != "pipeline" or not (out.parent / "package.json").exists(): sys.exit(f"{out}: not a folder called pipeline in a copy of the app")
    if not D.WORDS: sys.exit(f"no private word list at {D.WORDFILE}: nothing copied")
    for p in L:
        if p.is_symlink(): bad.append((p.name, "a link")); continue
        t = p.read_text(errors="replace"); bad += [(str(p.relative_to(R)), t[:m.start()].count("\n") + 1, m.group(0)[:60]) for m in D.PRIVATE.finditer(t) if not re.fullmatch(r"[\w.+-]+@(np|numba|cv2|K|J|s|P|R)\.\w+", m.group(0))]
    if bad: print("looks private, nothing copied:"); [print("  ", *b) for b in bad[:40]]; sys.exit(1)
    rel = [str(p.relative_to(R)) for p in L]; was = (out / LIST).read_text().split("\n") if (out / LIST).exists() else []; gone = [x for x in was if x and x not in rel and (out / x).is_file()]
    new = [x for x in rel if not (out / x).exists()]; other = [x for x in rel if x not in new and (out / x).read_bytes() != (R / x).read_bytes()]
    for what, x in (("new", new), ("changed", other), ("gone", gone)):
        if x: print(f"{what} ({len(x)}): {', '.join(x[:12])}{' ...' if len(x) > 12 else ''}")
    print(f"{len(L)} files, {sum(p.stat().st_size for p in L) / 1e6:.2f} MB{'' if new or other or gone else ': all as they are here'}")
    if dry: sys.exit(1 if new or other or gone else 0)
    for x in new + other: (out / x).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(R / x, out / x); os.chmod(out / x, 0o755 if x.endswith(".sh") else 0o644)
    for x in gone: (out / x).unlink()
    out.mkdir(parents=True, exist_ok=True); (out / LIST).write_text("\n".join(rel) + "\n")


if __name__ == "__main__": main()
