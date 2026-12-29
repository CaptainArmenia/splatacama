# A hill's or rock's shaded side that visitors look through: `tools/open_face/`

The folder's own notes: the order of its steps, and what went wrong on the way.

El aguilucho (`pirca13-c3`), 28 Dec 2026, live as v3 since that evening (fde3e1a). The rocky hill 22 to 40 m behind the pirca had "a hole in it" (the
owner). It was no hole: the whole side that faces the pirca, all of it in shade, had next to no splats. From where visitors stand 43 % of it was open,
and through it one saw the painted ground and the hill's far side. Now under 1 %, on phones too.

**Why:** the old training adds splats only where there is contrast. Dark rock in shade has none, and the drone looked down on the pirca, so the hill
stood small at the upper edge of its photos. Every scene trained that way can have it, wherever a face lies in shade. `find.py` names such places.

Everything runs from `~/datasets/pircas-work` with `tools/uvp.sh`, light steps through `near/far/light.sh`, heavy ones through `near/far/wait.sh`.
Work goes to `near/<site>/`. `S` = the scene (`pirca13-c3`), `LIVE` = its live `.splat`; `near_ground.py` calls the first patch's files `p1_f5.npz`
and so on, the second one's `p2_…`. An outline is `e,n;e,n;…` seen from above, always written `--in="…"`, or a leading minus is taken for an option.

## The order

| Step | Command | What it does |
|---|---|---|
| 0 | `find.py S=v2` | Where visitors look through: place, size, in how many views, a picture, and the view for `lookp.sh`. 50 s. Put El Aguilucho's
hill first by itself. The pipelines' `check` step runs it on every new version |
| 1 | `near.away` in `scenes.json` far enough that the photos which show the face get their depth (60 m there), a patch in `near.patches`, then
`near_ground.py S --patches-only --to views` | Depths, points, gaps closed, photos evened out, training views. A patch alone asks only for the photos
that show it |
| 1b | `middle.py S f5.npz f7.npz --in="<outline>"` | A flank all photos see at a flat angle: no two agree there, so it stays bare. Takes the middle
of all their heights |
| 2 | `open.py S LIVE v2 f7.npz open.npz --pic open.jpg`, `lack.py S LIVE lack.jpg f7.npz` | What is open, and what is closed but without detail (a
dark smear) |
| 3 | `zone.py f7.npz zone.npz --in="<outline>" --open open.npz --lack lack.npz --pic zone.jpg` | What is made anew. The rest stays live |
| 4 | `mix.py f7.npz zone.npz zf.npz 1.6 4.2` (computer), `… zl.npz 3.2 6` (phone) | Starting points close together in the zone, sparse elsewhere |
| 5 | `near_old.py`, `near_eyes.py --n 60`, `near_fit.py` with `--mid`, `--radius` | Training: 5000 steps and 720,000 splats for the computer, 3500
and 210,000 for the phone, 8 and 5 minutes (`near/pirca13/scripts/fit2.sh`) |
| 6 | `join.py S LIVE x.splat zone.npz f7.npz j.splat`; phone: `--near .1` | New inside, live outside |
| 7 | `ground.py S v2 <new> zone.npz f7.npz --not <noisy photos>` | The painted ground under the new rock, and not before what photos show behind it |
| 8 | `never.py S j.splat <new> w.npy 1200`, then `drop.py j.splat w.npy <count> out.splat` | Back to the size it had: what adds least to visitors'
pictures goes |
| 9 | `tight.py S <new> zone.npz open.npz LIVE,out.splat`, `find.py S=<new>`, `asphoto.py S out.splat out.jpg 0552,0560`, `lookp.sh` | How open it
still is; whether it is gone from the list; the photos beside it; the page |

`calm.py` darkens a pale rim of sunlit stone. A second patch goes through the same steps, and into the first one's file.

## What to know

- **The training fills only the circle of `--radius` round `--mid`.** What the zone has beyond it stays as good as empty, and `join.py` has already
  taken the old splats out: a smooth dark wedge at the hill's foot. A second, small patch closed it (`zone.py --beyond e,n,r`). For a small patch far
  from the cameras `near_tiles.py` needs `--share .05 --far 75`; with the usual `.3` it finds no view and stops with an error.
- **Leave out the side visitors can't see.** Few photos showed the hill's back. It came out 40 cm too far forward, in sunlit colours, and stood as a
  yellowish rim on the outline.
- **The old model's big dark splats have to go with the rest.** Judged by their middles alone, metre-wide smears stayed hanging before the new rock.
  `join.py` asks how much of each disc lies in the zone.
- **Sizes: by weight in visitors' pictures, not by size on the screen.** For the phone the second lost ten times as much (1.0 grey level on average
  instead of 0.1, 0.42 % gaps instead of 0.003 %).
- **The painted ground is only lowered near the new rock** (`--around 8`). Asked out to 30 m, two photos' noise let a bushy slope 19 m from the hill
  down by up to 3.9 m. That is live in v3: about a square metre of crinkled ground at (-30, -16), seen only from high above. The corrected ground is
  trial `s6` (99 mesh points, only `_land.bin` differs), for the scene's next version.
- **Only a part of an older model made anew: the scene keeps `plainBlur`.** Say so in `scenes.json`, `"near": {"plain": true}`: then `both.sh`,
  `near_app.py` and the measuring tools draw its trials plain, as the site will. Without it they came out 3 levels darker and softer than live, and I
  looked for a fault that wasn't there.
- **A new version's pictures are hard links to the old version's.** Copy them before painting into one, or the live version's change too.

## Real and made up

Real: the face, its left foot, its colours, the dark hollow under the big rock (it is in the drone photos). **Made up:** the back wall of that hollow
(0.9 m²) and about 3 m² bridged on the flank.

The scripts as they were used that day, with their trials, are in `near/pirca13/scripts/`; the outlines in `near/pirca13/zone4.npz` to `zone6.npz`.
