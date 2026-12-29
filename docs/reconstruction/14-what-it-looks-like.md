# 14. What it looks like: flaws and finished work

Calibrate your eye here before judging a scene. Every picture is the app's own page, the same viewpoint before and after a repair. The measurements didn't find most of these; someone looked.

## An ordinary training, near the visitor

![A rock with a plant hanging from it. Left: smears, needles, holes. Right: solid rock, separate twigs](images/needles.jpg)

Left, the first trained model alone. The rock is a few big smears one can look through, plants are needles, and the surface comes apart as soon as the camera is somewhere no photo was taken from. Right, the same rock measured in the same photos and trained again from those points ([chapter 5](05-near-ground.md)). **If any wall, rock or bush near the middle looks like the left side, the near ground isn't done.**

![Sand, gravel and bushes beside a well. Left: crossed needles and flat smears. Right: gravel, tyre tracks, leaves](images/ground-and-bushes.jpg)

The same for ground and plants. Plain sand is one flat smear on the left, gravel is a pile of crossed needles, and the bushes are tufts one can look into. On the right even the tyre track in the sand is there: it was in the photos all along.

## Hills that are only painted

![Rocky hills beside a pirca. Above: smooth cones with streaks. Below: rock with cracks and shadows](images/painted-hills.jpg)

Above, the hills are the sheet of painted land: outline and colours are right, but from beside the pirca they are smooth cones with their colours pulled down the slope. Below, splats measured in the photos ([chapter 6](06-hills-cliffs-shore.md)). Everything near the pirca was finished in both, every number was good, and still the whole looked wrong. `tools/painted_hills.py` counts this.

## A hillside that is missing

![A dark hill. Above: its shaded side a grey smear. Below: rock](images/open-face.jpg)

The side that faces the visitor lies in shade. An ordinary training adds splats only where there is contrast, so it had next to none there; one looks through the hill at its own far side. `tools/open_face/find.py` finds such faces in any scene.

## A cliff the photos cut off

![A cliff by the sea. Above: see-through, with soft balls along its top. Below: solid](images/cliff-edge.jpg)

The cliff's top lay above every photo's upper edge, so nothing taught what is there: torn rock, soft balls on the skyline. Below, made from other pictures of the same place, an earlier flight and the 360° photo (`tools/cliff_photos/`).

## Land taken for the sky

![A ridge. Above: it breaks off, a hole of sky in it. Below: whole](images/land-taken-for-sky.jpg)

Pale sand under a pale sky was masked as sky in most photos, so nobody measured it. The ridge breaks off and one sees through it. The remedy is in the masks, not in the splats: `tools/sky_land.py`, then the painted land and the hills again.

## Behind an edge, from above

![A pirca above a rocky coast, from the air. Left: two brown combed slabs stand in the sea behind the edge. Right: a cove with rocks and surf](images/behind-the-edge.jpg)

From eye level both look the same. From 10 m up, brown slabs with combed streaks stand where the ground falls away to the sea (left): only photos from high up look down there, and they had been matched with low ones. **This is why every scene is looked at from 8 and 20 m up as well.**

## Thinned, and drawn plain

![Gravel and low plants round a pirca from high up. Left: pale, a hard black-and-white grain. Right: calm, as in the photos](images/pale-from-above.jpg)

The same scene at the same number of splats. Left, thinned without making up for what went, and drawn plain: pale, with a grain. Right, refitted after the thinning and drawn faded ([chapter 7](07-finished-files.md)).

## How to use these

Take the same kinds of view of your scene: beside the place looking past it, close to a bush, from 10 and 20 m up looking down behind every edge, and from the farthest zoom. Put each beside the photo nearest to it. If one looks like the left or upper picture here, [08-repairs.md](08-repairs.md) has the cause and the remedy.
