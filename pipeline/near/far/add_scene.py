"""add_scene.py <new id> <like this scene> '<json: what differs>'   a further entry in scenes.json, a copy of another one with some settings changed or added (null takes one away), put right behind it as text; checks that nothing else changed"""
import json, os, re, sys
f = os.path.expanduser("~/datasets/pircas-work/scenes.json"); s = open(f).read(); old = json.loads(s); new, like, diff = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); assert new not in old, f"{new} is there already"
i = s.index(f'"{like}": {{') + len(f'"{like}": '); obj, end = json.JSONDecoder().raw_decode(s, i); assert obj == old[like]
entry = {a: b for a, b in {**obj, **diff}.items() if b is not None}; body = json.dumps(entry, ensure_ascii=False, indent=2).replace("\n", "\n  "); t = s[:end] + f',\n  "{new}": {body}' + s[end:]
got = json.loads(t); assert got == {**old, new: entry}, "something else changed"; open(f + ".new", "w").write(t); os.replace(f + ".new", f); print(new, "added:", json.dumps(diff, ensure_ascii=False)[:300])
