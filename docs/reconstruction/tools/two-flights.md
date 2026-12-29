# Two flights over neighbouring places

Chapter 5, "Two flights". Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/two_flights_fit.py

```text
two_flights_fit.py <points of A> <points of B> <east,north> <out.npz>   how scene B's frame lies in scene A's, for tools/two_flights.py: k, R, t (a
place x of B lies at k*R@x + t in A).

From the same distinctive points measured by both flights: tools/cliff_photos/feat.py <scene> <file> collects each scene's (under a minute, 3 GB).
<east,north>: where B's middle lies in A's frame, roughly, from the sites' latitude and longitude (5 m off does no harm). Pairs are looked for within
8 m of where they should be, a turn, a shift and a scale found among many wrong ones, then fitted to the right ones. Ña María, 28 Dec 2026: 2,996
pairs within 15 cm, half of them within 2.5 cm, the same in the east, west, north and south: about a minute, 0.6 GB. If the thirds at the end differ
by more than a few cm, one of the two is bent: then both flights belong in one tools/sfm.sh. Run it with tools/uvp.sh.
```

## tools/two_flights.py

```text
two_flights.py <scene> <the other scene> <fit.npz> <new scene id>   two flights over neighbouring places, as if all photos had been taken for the
first one.

Ña María's two pircas are 30 m apart and were photographed ten minutes from each other: the second flight looks from above on slopes that the first
one shows from eye level only. Each photo's depth is measured in its camera's own frame, so nothing has to be measured again: the other scene's
cameras are turned and moved into the first one's frame and their depths multiplied by the scale between the two. (Its near depths,
tools/near_stereo.sh, must be there: they fill the far ones' hole round its own middle.) <fit.npz> (tools/two_flights_fit.py) holds k, R, t: a place x
of the other scene lies at k*R@x + t in the first one. Both must be turned level already (cameras.npz).

Writes env2/<new>/: cameras.npz, photos/ (links to both folders), stereo_full/, near_a/, open.npz, model_depth.npz, tone.npz of both; what describes
the place itself (elevation, satellite, shore) from the first one. Its heights, surface and colours have to be made from there on:
tools/surround_points.py, then near/far/ground_again.sh. scenes.json needs an entry <new> with "site": the first one's site. Run it with tools/uvp.sh.
```

## tools/two_flights_level.py

```text
two_flights_level.py <fit.npz: B in A> <A's tone.npz> <B's tone.npz> [--least 4]   how much brighter scene A shows the same ground than scene B: what
two_flights_splats.py --odds wants, printed as r,g,b

Each scene's near ground is trained at the level of its own live version (near_tone.py --like), and those were made from different photos: at Ña María
one was a stop brighter than the other. Taken where both evened-out photo sets show the same place (within 35 cm, seen in --least photos in each).
LOOK at the lines by distance and by brightness: if they differ by more than .1, one shift isn't enough.
```

## tools/two_flights_splats.py

```text
two_flights_splats.py <scene A> <scene B> <fit.npz: B in A> <B's file.splat or points.npz> <out>  [--gain r,g,b] [--odds r,g,b]   what was made in
scene B's frame, carried into scene A's (tools/two_flights.py: neighbouring places)

Ña María's pircas stand 31 m apart: each is trained in its own scene, with its own model around it, and stands in the other's scene as well, the same
splats. Files (.splat): places, sizes and turns are carried over by the one turn, shift and scale between the two scenes' files; that is found from
what visitor.load() makes of both, so nothing about the files' axes is written down here twice. Points (.npz of near_seeds.py, near_fill.py ...: p, n
and whatever else is in it).
--gain: B's colours times this, in linear light. --odds: moved by this in log-odds of the light instead, the scale near_tone.py levels photos in: the
difference of the two scenes' levels (tools/two_flights_level.py measures it on ground both show); at Ña María it was the same from the darkest to the
palest ground and at every distance, 0.98, 0.94, 0.88, where a plain factor would burn the pale sand out.
```
