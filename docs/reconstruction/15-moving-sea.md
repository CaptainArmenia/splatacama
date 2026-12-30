# 15. A sea that moves

At Pozo de agua dulce the sea of the photos moves: waves come in, break over the site's own sandbars, leave their foam behind and run out on the sand. It has been live since 30 December 2026. In the other scenes the photos' sea is a still picture, and stays one until the owner has seen it move there and said yes.

![The bay from a few metres up. Above: the drone's photo. Below: the app](images/moving-sea.jpg)

Above, one of the drone's photos. Below, the app from the same place, at some second of its clock. The two aren't meant to show the same moment. What has to agree is how much of the water is white at each distance from the shore, how long and how thick the white pieces are, how the rows lie, and the colours.

Moving water had been tried before, as a drawn sea: a surface with waves, foam from a texture, reflections of the sky. It looked drawn, and the owner had it taken out (only Quebrada Cachinales still has it, with its synthetic terrain). This is something else. The water keeps the photos' own colours, the foam has the shapes of real foam in a photograph, and how both change was measured on real waves. No surface moves and no water is simulated.

## The idea

Look at one spot on the water. A front passes, and it turns white. The foam stays about there, opens into lace, and is gone when the next front comes. So what a spot looks like depends on two things: **which wave passed it last, and how long ago**. If every pixel can work those out for itself, the sea moves. Nothing has to be remembered from one picture to the next, so it can be drawn for any second, from any side.

For that the app has to know, for every place in the bay:

- how far it is from the water's edge, because the pace of a wave goes by the depth;
- how far along the shore, because a wave isn't the same everywhere along its front;
- when a wave gets there, because a swell bends into a bay;
- how easily waves break there: over the sandbars, not in the channels;
- what the water looks like without foam.

All of this is in the photos the scene was made from. How fronts and foam move is in pictures taken seconds apart.

## What was measured

**The pace, in the site's own photos.** 35 of the 88 show the sea, all taken within eight minutes. Laid flat on the water, two of them taken 5 to 8 seconds apart show how far each front came in between: 4 to 4.5 metres a second far out, 3.5 halfway, 3 near the beach. That is how waves behave in shallow water, and one line fits it: pace² = 6.37 + 0.061 × metres from the shore. Over the last 12 metres a front slows down evenly, like something thrown up a slope, and stops.

**Where they break, in the same photos.** In those eight minutes more than thirty waves came in. How often a place is white in those photos says where the sandbars lie: about a quarter of the time within 60 m of the shore, a third to more than half farther out.

**The foam, in a video.** The day before, the drone had filmed a beach 5 km up the coast. COLMAP finds where each of 115 frames was taken from, the drone's recorded speed gives the scale (within 2 %), and the frames are laid flat on the plane of the beach. Now take one line across the waves and put it under itself, frame after frame:

![One line across the waves, over 21 seconds. Above: the video. Below: the app](images/moving-sea-stack.jpg)

170 m from left to right with the beach on the right, 21 seconds from top to bottom; above the video, below the app. (Black: outside the video's picture.) A front is a slanted edge, and its slope is its pace. It bends down as it climbs the beach and stops. **The foam behind it hangs almost straight down: it stays where it is**, and drifts back by about a metre a second. This is what drawn waves get wrong. They slide the foam along with the front, and the sea looks like a printed cloth being pulled ashore. No single picture shows the mistake, but everybody sees it.

How the foam goes, from the same frames:

| Seconds since the front passed, and the half second after | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Water under foam | 94 % | 75 % | 62 % | 59 % | 57 % | 52 % | 44 % | 18 % | 8 % |

**The foam's shape, in one still of that video.** 24 × 24 m of foam laid flat, 2.3 cm a pixel, its edges joined so that it repeats without a seam. Then it is read as a landscape: the brightest thread is the highest.

![Four squares of foam. Left: as photographed. Then the same foam covering 90, 50 and 12 % of the water](images/moving-sea-foam.jpg)

Left, the foam as photographed. Then its landscape under water at three levels, so that 90, 50 and 12 % of it stand out. The thin film goes first and the threads stay to the end, as in the video. So one small picture serves for foam of any age.

## From the photos to a file

`tools/moving_sea/make_sea.sh` does it in half a minute, from the scene's camera positions, its land and its photos. Its folder has [notes of its own](tools/moving_sea.md): each step, its picture to look at, the checks.

| Step | What it does |
|---|---|
| `flat_photos` | Lays every photo that shows the sea flat on it, north up |
| `field` | Finds the water's edge in the land's picture, and from it the distance to the shore, smoother and smoother farther out. Takes the foam out of the picture: at each place the darker ones of the pixels round it |
| `along` | Gives every place its metres along the shore |
| `travel` | Lets a swell run in from the open sea at the measured pace, and notes when it gets where. That bends it round the headland and into the bay |
| `breaks` | Counts how much of the time each place was white |
| `values` | Writes all of it down for each point of the land's mesh |
| `coarse` | Makes a mesh of its own for the sea (see below) |
| `pack_sea` | Writes the file, 260 KB |

![The bay from above, painted from the photos, with thin red lines along its white bands](images/moving-sea-fronts.jpg)

The picture that decides is `travel.jpg`: the land's own picture from above, with the computed fronts in red, 14.5 seconds apart. Two numbers are found by looking at it, the way the swell comes from and the time between two waves. They are right when the lines lie along the white bands and as far apart as those are. Here a swell towards 52° from north did; with 65° the lines crossed the bands.

## In the app

[src/effects/movingSea.ts](../../src/effects/movingSea.ts) is the sea's part of the land's shader ([photoLand.ts](../../src/effects/photoLand.ts)). For one pixel, in this order:

1. **The waves under way** are listed once a picture, outside the shader. One comes every 14.5 seconds. Each has a number, and from that number come its size, how late it is here and there along the shore, how far up the beach it reaches, and where it is strong. So it stays the same wave from far out to the sand, and no two are alike until the numbers start again after two hours. Near the shore a small one runs between two large ones.
2. **Which passed last?** A front with so many metres to go needs so many seconds, by the measured pace. Held against the time a wave is due at the shore, that says how long ago it passed here. The pixel takes the last three that did, and the next one.
3. **White or green?** The wave's strength at that point of its front, against how strong it has to be to break there. Far out it breaks over a hundred metres of its front and more, close in by pieces of some twenty.
4. **The water:** the photos' colour without foam, with moving ripples.
5. **The foam each wave left**, the oldest first: its age says how much of the water it covers, and the landscape of foam says which part. Right behind the front lies the roller, which is all foam: a metre or two of it near the shore, some ten far out.
6. **The front itself.** For somebody on the beach a wave stands up and hides what is behind it. The pixel works out where the line of sight to it would meet the front, and shows that instead: a steep green face, or foam tumbling down. So waves stand up although the surface is flat.
7. **The still picture** where no foam lies: at the wet edge of the sand, and far out. Between 380 and 470 m from the shore the movement fades into it.

### What keeps it light

- **A mesh of its own.** The land's mesh is made for looking at ground. Over the sea its triangles are slivers: in a headset beside the well 4.4 pixels wide and half a pixel high. A graphics chip works in blocks of 2 × 2 pixels, whole ones for every triangle, so each pixel of sea was worked out more than eight times. The open sea needs 6,351 triangles instead of 103,837, and now it is three times (on a computer 1.7 instead of 3.5).
- **The splats aren't drawn again** while the camera rests and only the sea moves: they are kept in a picture of their own, with the sea drawn under it ([meshAntialias.ts](../../src/utils/meshAntialias.ts), `setApart`). First they have to settle, or a slow device would keep a picture that isn't quite finished. Not in a headset, where every picture is new, and not by night or in fog.
- **No more pictures than one can tell apart:** at rest a new one is drawn when the fastest wave in view has moved 0.7 of a pixel, and at least 30 a second.
- **Far off a pixel is many metres of sea.** There three points of it are worked out and evened out, and the finest foam is only an average. The foam's file holds the square of each height too, so that from afar the foam covers as much as from near.

### When it stands still

Where the visitor's device asks for less motion, with `?stillsea` in the address, and when one of its files doesn't load. The scene then looks as it did before the sea moved.

## What it costs

Milliseconds for one whole picture on one Mac (Apple M5 Pro), with the still sea and with the moving one, from three viewpoints:

| | Still | Moving |
|---|---|---|
| Phone's size, 1080 × 2340 | 2.25, 2.00, 2.75 | 2.35, 2.35, 3.45 |
| The same at rest: only the sea is drawn again | 0 | 0.8 to 1.05 |
| Computer, 2880 × 1800 | 6.15, 4.30, 7.25 | 6.50, 5.40, 8.20 |
| Headset, one eye, beside the well | 5.90 | 6.10 |
| Headset, one eye, at the water's edge | 1.15 | 1.70 |

**No real phone and no real headset has been timed.** Their chips are many times slower, and slow at other things. An emulated headset draws it without errors, which proves that it works, not that it is fast. To try it on a real one, open the scene with and without `?stillsea`.

The download grows by 1 MB: 0.26 for the site, 0.73 for the three files every moving sea shares.

## Real, estimated, invented

- **Real:** the water's colours; where the bars and channels lie, and how often each is white; how fast the fronts run; the shapes of the foam, how it opens and fades, that it stays behind.
- **Estimated:** the water's colour under foam that never clears for long; the direction of the swell and the time between waves, both from one day; how high the waves stand.
- **Invented:** every single wave: when it comes, how large it is and where along its front it breaks (by chance, within the measured shares). Also the look of a front seen from the beach, and the ripples. The foam and the way it fades belong to another beach on the same coast.

It is always the sea of that noon in November: no tide, no other swell.

## Is it right?

The checks are in the same folder ([their commands](tools/moving_sea.md)). The one that matters puts the page's camera where the drone was and compares the sea with the photo, by distance from the shore. Eight photos against six moments each:

| Metres from the shore | 4–15 | 15–30 | 30–50 | 50–80 | 80–120 | 120–170 | 170–230 | 230–300 | 300–380 |
|---|---|---|---|---|---|---|---|---|---|
| Light in the photos (1: white) | 0.40 | 0.41 | 0.43 | 0.48 | 0.61 | 0.61 | 0.59 | 0.65 | 0.74 |
| In the app, moving | 0.41 | 0.43 | 0.43 | 0.49 | 0.60 | 0.62 | 0.63 | 0.67 | 0.69 |
| In the app, still | 0.39 | 0.45 | 0.42 | 0.43 | 0.57 | 0.57 | 0.56 | 0.59 | 0.63 |
| White pieces in the photos, metres long | 12 | 23 | 21 | 21 | 143 | 243 | 333 | 405 | 854 |
| In the app, moving | 30 | 22 | 23 | 38 | 106 | 183 | 273 | 416 | 285 |

The others look for waves that jump or vanish, for dots along far crests, and at night, fog, a resized window, a slow device, Safari and missing files.

## What it taught

- **Look at time as a picture.** One line across the waves, frame under frame, shows at a glance whether foam stays or slides. In a film one only feels that something is off.
- **The light was right, and the breakers were wrong.** At every distance the sea was as bright as in the photos, with breakers too long, too thin, and too few near the beach. Counting the white pieces showed it. An average hides what the eye sees first.
- **The cost sat where nobody looked:** not only in the long shader, but in triangles thinner than a pixel, for which the chip works everything out many times over. Ask how large the triangles look before making a shader shorter.
- **What is kept must be finished.** Splats are only sorted and placed for good a moment after the camera has stopped. A picture of them kept too early stayed a little wrong until the next move.
- **No numbers in a picture's transparency.** Safari's engine changes the colours of a picture where it is transparent, by up to 173 of 255. Four fields of noise in one picture became waves in other places. They are plain bytes now.

## Another beach

1. Ask the owner first. A yes to one sea isn't one to the next.
2. **It has to be a beach.** Waves that run up sand are all this knows. At a rocky shore the water rises and falls, breaks round every rock and pours back, and nobody has measured that yet.
3. Write a `place.json` ([the notes](tools/moving_sea.md) say what goes in) and run `make_sea.sh`. Look at the picture of each step, most of all at `travel.jpg`.
4. Measure the pace and the time between waves in that site's photos. **Both are constants in the code, as they are at Pozo de agua dulce.** If they differ, they have to move into the site's file.
5. Tune against the photos with `check_photos.py`, then run all the other checks.
6. The file's name goes into the entry, as `movingSea` in `environment.land`.

**When a scene with a moving sea gets a new version of its land, its sea file must be made again.** The file says "this point of the mesh, these triangles", and in another mesh those are others: the waves tear and the ground has holes. `pnpm test` stops such a pair. Without a new file, take `movingSea` out of the entry, and the sea stands still.
