# A cliff the scene's own photos cut off, from other pictures of the place: `tools/cliff_photos/`

The folder's own notes: the order of its steps, and what went wrong on the way.

Pircas de Amaro (`pirca2-05-c3`), 28 Dec 2026, live as v5 since that evening. The November flight looked down on the pircas, so the cliff 40 to 170 m
to the north-east stood only at the upper edge of a few photos: smeared walls, see-through rock, soft balls on the skyline. An **older flight**
(`~/datasets/pircas2/Pirka 5/`) and the site's **360° photo** (`~/datasets/pircas360/DJI_0281.JPG`) show it whole and sharp. These scripts make splats
from those pictures and put them in the old ones' place. They name this scene and its places: copy them and change the numbers for another one.

Work files: `near/pirca2-05/cliff/` (`mono/` fine pictures and distances, `work/` camera places, `work/scripts/` every script of the day, also the
trials). `W` below = that `work` folder. Everything runs from `~/datasets/pircas-work`, heavy steps through `tools/capped.sh`.

| Step | Script | What it does |
|---|---|---|
| 1 | `feat.py`, `reg.py`, `reg2.py` | Where the older photos stood: their points matched with the scene's measured ones |
| 2 | `panoreg.py`, `pieces.py`, `turns.py`, `turns_far.py`, `seam.py`, `pieces_left.py`, `turn_left.py` | The 360° photo is **stitched from rigid
pieces, each a little askew**: every piece gets its own turn and place. With one turn for the whole ball the misfit jumped from piece to piece |
| 3 | `virt.py`, `finecut.py` | Straight, sharp pictures towards the cliff |
| 4 | the depth model, then `monotie.py` / `layers.py` | Distance for every pixel: the model's shape, tied to measured points, near and far rock
apart. In the dark the border between the two is drawn by hand (`mono/hand.json`) |
| 5 | `feet.py`, `surfdist.py` | Rocks in the surf: their distance follows from where they meet the sea. **A rock whose foot is hidden behind another
comes out too near:** match it with other photos |
| 6 | `seeds.py` | The surface as points: `i.npz` for computers, `p.npz` (coarser) for phones |
| 7 | `trainset.py`, `fit.sh` | The pictures in the scene's colours, then the training: `x4.splat` (309,000), `x5.splat` (85,000) |
| 8 | `join.py` with `mirrored.py` and `moves.json`, `trim_tops.py`, `last_bits.py`, `cut_to.py` | Into the scene, all in one: `joins.sh <trial name>`
(5 minutes, computer and phone, packed) |
| 9 | `ground.sh` (`carve.py`, `dark.py`, `coast.py`, `land_drop.py`, `land_patch.py`) | The painted ground under and behind it, 40 s |
| 10 | `uview.sh`, `high.sh`, `rays.py`, `pick.py` | Look: the owner's own view, six other places, what a line of sight meets, which splats make a
pixel |

## What to know

- **Moving a rock out without training again:** scale its splats, places and sizes, about the photo's own place. That photo still sees the same
  picture, and the distance is right. The big surf rock went from 155 to 161 m that way.
- **Far rock on the photo's border with near rock** (within 5 pixels) has the near rock's colour: thorns on the skyline once you stand elsewhere, and
  the copying below multiplies them. `join.py` leaves it out.
- **What no photo shows, but a visitor could see past an edge:** moved, partly turned copies of the real rock beside it (`mirrored.py`). Only where
  nothing stands for that eye, or something more than 20 m behind. Only the first two moves may stand against the sky. Afterwards `trim_tops.py` takes
  off narrow spikes and loose bits; the phone's file follows the computer's skyline (by its own, coarser one it got a notch).
- **Keep old splats where the new surface has gaps,** and old soft ones on slopes where phones have nothing else: taking them all left 1,456 m² bare
  on phones. `scene_check.py` says so.
- **A photo from above paints a tall rock's top flat on the sea behind it.** The mesh then has a false mound there: back to sea, with the surf beside
  it mirrored.
- **An inner face no photo shows** (a gully's wall) shows the painted ground: a pale spot in the shade. Rock texture on it, then `dark.py` down to the
  brightness beside it.
- **Small rocks in the surf known from one photo at eye level** look right from there and are up to nine times as deep as they are wide: from 20 m up,
  squiggles in the foam (the person finder took one for a person). `last_bits.py` makes them as deep as wide. Taking them out was worse: from the
  ground a flat dark lens was left on the water. The computer's file says what is one rock, for the phone's too.
- **Put the page's picture from the 360° photo's own place under the photo.** That showed, late, a pale dot in the dark hollow of the far wall: a hole
  of 1 x 2 m with the sunlit hillside behind it.
- `land_patch.py --from`: no water in the source discs, or the new ground gets turquoise in it.
- **Look from high up and from the far side before calling it done.** From the owner's viewpoint it was right hours before it was right from the other
  six.

## Real and made up

Real: the cliff, the rocks in the surf, the cove with pebbles and dark rock behind the crag (photos from above show it), the far coast between -3° and
16°. **Made up:** the strip behind the crag's edge and in its slits, the hollow behind the near rocks beside the big surf rock, the water where the
false mound stood, the texture of the dark ground in the cove and of the far hillside, the gully's inner wall, the shade in the far wall's hollow, the
far coast right of 16°.
