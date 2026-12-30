"""set.py <scene> near|shore '<json>'   puts settings into a scene's "near" or "shore" in scenes.json (merged with what is there; null takes one away, "null" in quotes writes a null: that step is not done), as text, and checks that nothing else changed"""
import json, os, re, sys
f = os.path.expanduser("~/datasets/pircas-work/scenes.json"); s = open(f).read(); old = json.loads(s); name, K, new = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); assert K in ("near", "shore"), K
i = s.index(f'"{name}": {{') + len(f'"{name}": '); dec = json.JSONDecoder(); obj, end = dec.raw_decode(s, i); assert obj == old[name]
merged = {a: (None if b == "null" else b) for a, b in {**obj.get(K, {}), **new}.items() if not (a in new and b is None)}; line = json.dumps(merged, ensure_ascii=False)
if K in obj:
    j = s.index(f'"{K}":', i); k = j + len(f'"{K}":'); k += len(s[k:]) - len(s[k:].lstrip()); o2, e2 = dec.raw_decode(s, k); assert o2 == obj[K] and e2 < end; t = s[:k] + line + s[e2:]
else:
    k = end - 1; body = s[i:k].rstrip(); indent = re.search(r"\n(\s*)\"", s[i:end]); ind = indent.group(1) if indent else "  "; close = s[i + len(body):k + 1]; t = s[:i] + body + ",\n" + ind + f'"{K}": ' + line + close + s[end:]
got = json.loads(t); want = {**old, name: {**old[name], K: merged}}; assert got == want, "something else changed"; open(f + ".new", "w").write(t); os.replace(f + ".new", f); print(name, K, line[:220])
