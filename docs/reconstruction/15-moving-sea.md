# 15. A sea that moves

At eight places the sea of the photos moves. At Pozo de agua dulce, since 30 December 2026, waves come in row behind row, break over the site's own sandbars, leave their foam behind and run out on the sand. At the beach of Pirca Las Locitas, since 31 December 2026, one wave at a time comes in green, breaks at the foot of the gravel, runs up it and slides back. At Pirca del Rubio Mugre, since the same day, the swell turns white among boulders and drains away in threads of foam. On 1 January 2027 five more followed: the harbour of Pirca del Chango Amaro, the surf of Pircas de Amaro, and the bay of Caleta Ardiles as one sees it from each of its three pircas. In the other scenes the photos' sea is a still picture, and stays one unless the owner asks for more.

No two shores have the same waves, so there are three kinds of sea, each with a shader of its own, and every place has its own numbers. This chapter takes the flat beach first, because most of it holds for all of them. [The steep one](#a-cove-that-ends-on-a-steep-beach) and [the boulders](#a-shore-of-boulders) follow with what is different there. The [five others](#five-more-shores) use the boulders' shader: what was new with them is which picture of the water to move, and how to measure a sea nobody filmed.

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

## What was measured at Pozo de agua dulce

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

`tools/moving_sea/make_sea.sh` does it in under a minute, from the scene's camera positions, its land and its photos. Its folder has [notes of its own](tools/moving_sea.md): each step, its picture to look at, the checks.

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

## A cove that ends on a steep beach

![Three times the same beach. Left: photos. Right: the app](images/moving-sea-steep.jpg)

Left, photos of the beach below the first pirca of Pirca Las Locitas: a wave that begins to break, one that falls, one that runs up. Right, the app from the same places, at seconds of its clock that come close.

The idea is the same: which wave passed last, and how long ago. So are the foam, the ripples and the noise. Hardly anything else is:

| | Flat beach, Pozo de agua dulce | Steep beach, Pirca Las Locitas |
|---|---|---|
| The shore | an open bay with sandbars for 300 m, sand | a cove 90 m wide and 200 m long between walls of rock, coarse gravel that rises 14 cm in a metre |
| Waves in sight | many rows, one behind the other | one. It stays green until the last few metres |
| Where they break | over the bars and again close in, in pieces | at the foot of the gravel, all along it within a second |
| The water's edge | stays about where it is | runs up 3 to 10 m with each wave, and back |
| The foam | half of it is still there after ten seconds | open after two or three seconds, nearly gone after six |
| Under a wave | the same sand and water as in the picture | wet gravel, which the picture of the land shows only here and there |
| Between two waves | 14.5 seconds | 12.6 seconds |

So it has another shader, [steepBeach.ts](../../src/effects/steepBeach.ts). What both share is in [seaParts.ts](../../src/effects/seaParts.ts).

### Measured in the photos alone

There is no video of this beach. But the drone took its photos in series, mostly four to six seconds apart, and 46 of the 84 show the beach. To compare them they have to lie on each other. Each one is laid on the beach's real ground, not flat on the sea, and straightened along a line that follows the beach (`beach_strips.py`):

![Two photos of the beach, straightened, five seconds apart](images/moving-sea-steep-strips.jpg)

Metres along the beach from left to right, metres seaward downwards; black is what a rock hides, or what lies outside the photo. Above, a large wave has just reached its end and its foam has opened. Five seconds later, below, that water has run back, the gravel lies bare, and the next wave falls. Three lines are read off such strips: red, where waves break; yellow, where most of them end; green, how far up the largest get. The rest comes from pairs of photos in a row:

- **Up the gravel** a front slows down evenly, like a ball rolled up a slope: with t seconds left it still has 0.33 × t² metres to go. That makes some five seconds from the breaking to the end.
- **How far** that is changes along the beach: 3.5 m behind the big boulder at one end, 10 m a little farther on, 6 m in the middle, 1 m at the other end.
- **Farther out** the water gets deeper and the front faster: pace² = 6.5 + 0.6 × metres.
- **Back down** the edge slides 0.22 × t² metres in t seconds.
- **It breaks** in pieces 3 to 12 m long at first, and in one white band a second later.
- **The time between waves** is the weakest number. Photos that show two waves at the same stage lie 11.5, 13, 14, 63 and 165 seconds apart; the last two are 5 and 13 times 12.6.

### Two pictures the land doesn't have

The land's picture shows the beach at one moment, with the water on it. When a wave draws back, the app needs the gravel that lies under it; when foam opens, the water without foam. No photo shows all of either, and each shows some. `beach_pictures.py` lays the photos on the beach and takes from each what it shows best: the wet gravel from five of them, the clear water from six and the land's own picture. Together the photos show 27 % of that gravel bare. The rest is put together from small pieces of what they do show, laid over each other at random so that nothing comes back in rows. Of the clear water they show 91 %.

### What its shader does

![One wave of the app, in eight steps](images/moving-sea-steep-wave.jpg)

One of the app's waves, in seconds from when it begins to break, until the next one does. For each pixel:

1. **How far to the beach, through the water.** The nearest shore is a wall of rock beside the wave, which says nothing. `cove.py` works out the way the water takes, and where on the beach it ends.
2. **The waves** come in sets of about seven: a few large ones after each other, then hardly any. The larger one is, the farther out it breaks and the higher it runs.
3. **The water's edge** goes up with the front and slides back after it. What it leaves bare is the picture of the wet gravel, and it shines: for two or three seconds the sky lies in the water that runs off it, then only in the hollows.
4. **The front stands up** where the line of sight meets it, as on the flat beach. But here one looks along it, at a slant, so every piece of its crest has a direction of its own. It is green first, with the sun glittering along its top. Then foam starts at the crest and spills down the face in half a second.
5. **The foam** goes up with the wave, slower than its front, and comes back with the water.
6. **Round each rock** that stands in the water a wave leaves a wash that is gone after a few seconds.
7. **The foam that is in the land's own picture** comes with each wave, too, and fades. For that every point knows its water's colour without foam, and how much of the foam there stays between waves.

### From the photos to its files

`make_sea.sh` sees from the place's `place.json` which kind it is. For a steep beach it runs `beach_pictures`, `cove`, `cove_values`, `coarse` and `pack_sea`, in 77 seconds, and writes two files: the sea's (186 KB), which here also carries the waves' numbers, and the beach's picture (719 KB).

### What it costs

On the same Mac, in milliseconds for one picture:

| | Still | Moving |
|---|---|---|
| Phone's size, from the pirca and low over the beach | 2.20, 1.45 | 2.45, 1.90 |
| The same at rest: only the sea is drawn again | 0 | 1.0 to 1.2 |
| Computer, the same two places | 4.95, 2.05 | 6.00, 2.40 |
| Headset, one eye, by the pirca and at the beach | 6.15, 2.75 | 5.90, 2.70 |

In a headset it costs no more than the still sea, because the sea's own mesh saves what the waves take: with the land's triangles each pixel was worked out six times, with these twice. **It hasn't been timed on a real phone or headset either.**

### Real, estimated, invented

- **Real:** the colours of the water and the gravel; where waves break, how far they run, how they slow down and slide back; how fast the foam opens and goes.
- **Estimated:** the time between waves; how high they stand.
- **Invented:** every single wave; the last metres of the beach behind the boulder, which no photo shows (its pictures are mirrored there); the wash round the rocks. Most of the wet gravel is real gravel, but from elsewhere on this beach. The shapes of the foam come from the filmed beach.

### Is it right?

The same check as above, `check_photos.py`, with fourteen photos against ten moments each. The metres count from the line along the beach, seaward; below 0 is up the gravel:

| Metres | −6 to −3 | −3 to 0 | 0–2 | 2–4 | 4–6 | 6–8 | 8–11 | 15–25 | 25–50 | 50–100 | 100–160 | 160–250 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Light in the photos (1: white) | 0.31 | 0.30 | 0.29 | 0.26 | 0.23 | 0.19 | 0.14 | 0.15 | 0.19 | 0.21 | 0.23 | 0.38 |
| In the app, moving | 0.29 | 0.28 | 0.24 | 0.25 | 0.24 | 0.19 | 0.15 | 0.15 | 0.18 | 0.19 | 0.22 | 0.27 |
| In the app, still | 0.29 | 0.29 | 0.26 | 0.25 | 0.25 | 0.17 | 0.13 | 0.15 | 0.18 | 0.19 | 0.23 | 0.35 |
| White in the photos, % | 3 | 5 | 9 | 7 | 4 | 3 | 0 | 0 | 1 | 2 | 3 | 13 |
| In the app, moving, % | 1 | 1 | 3 | 6 | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 3 |

It is right where waves break and out to 160 m. **Two things aren't:** the last metres of a run carry less white than in the photos, and at the cove's mouth the app lets too much of the foam go between waves; even the still picture has more. Neither had stood out when photos and app were compared by eye.

## A shore of boulders

![Twice the same shore. Left: the drone's photos. Right: the app](images/moving-sea-rocks.jpg)

Left, two photos of the cove below Pirca del Rubio Mugre: its right half, and the pocket of gravel below the pirca. Right, the app from the same places. Again the two don't show the same moment.

Here no wave is seen coming. The water is deep up to the rocks, so the swell reaches them unbroken and turns white among them:

- **A wave** is a ragged line of solid white that runs in at 4 m a second by the shore and up to 6.5 farther out.
- **What it leaves** is white for two or three seconds. Then the foam drifts back out, opens into threads over milky water, and is gone after some ten.
- **The water's edge** stays where it is between the rocks. On the two pockets of gravel it moves by 3 to 6 m.
- **Between two waves** pass 13 seconds.

Its shader is [rockyShore.ts](../../src/effects/rockyShore.ts).

### Measured on this very shore

The video that gave Pozo de agua dulce its foam begins over this cove. `rocks_video.py` finds where each of its pictures was taken, by the details it shares with the site's own photos, and lays it flat on the sea in the site's metres. Then only the water moves. It follows 7,000 spots of 40 cm for 17 seconds, five pictures a second:

- **When a wave gets there.** The white runs along the shore at 5 m a second and more. A swell that comes round the headland and slows down where it gets shallow explains when each spot turned white, 0.4 seconds off.
- **What it does there.** Where the front has passed, a spot is white at once, and it passes spots side by side up to two seconds apart. From then on all of them follow one line: they hold for 2.6 seconds and fade at one pace. (Counted in spreads of a bell curve, not in per cent.) What differs is only how readily a spot turns white.
- **How readily** each spot does is counted in 20 of the site's photos: how many of them show it white.

### Its pictures

Every photo of this cove has white water somewhere, so none shows it calm. `rocks_pictures.py` lays them flat, evens out their colours by the open water they share, and takes each spot from the photos that show it clear and least milky. Four pictures come of that, in one file of 112 KB:

- the calm water of the whole cove;
- the same, finer, close to the site, with the gravel as it lies there at the lowest water;
- how readily each spot turns white;
- where rocks stand out of the water. No foam is drawn there.

### Foam of its own

A flat beach's foam is a sheet that opens round holes. Between boulders it is a net of threads, 2 to 5 cm wide and half a metre apart. So this kind of shore has a tile of its own, 16 × 16 m, put together from squares of the site's photos where their seam shows least (`rocks_foam.py`). Between the threads the water is milky with air. The app draws that as well, and it clears more slowly than the threads.

### Two things nobody saw while the sea stood still

- **The painted land dips under the edge of the splats,** by up to 3 m. They hide it. But moving foam would climb out of a pit. So each point of this sea carries how much higher the water really lies, and the water hides the splats under it. Not round rocks that stand in the water by themselves: most of such a rock lies under the surface, and it would drown.
- **The photos' own sea was among the splats:** foam and blue water at the feet of the rocks, some 6,800 splats of three million. Under moving waves they hung in the air as white and blue-green flecks. `still_water.py` finds them by their colour, bluer than any rock of the same light, wherever water gets to. The scene has new 3D files without them.

### What it costs

On the same Mac, in milliseconds for one picture, at the gravel, over the cove and close to the water:

| | Still | Moving |
|---|---|---|
| Phone's size | 1.00, 2.45, 1.05 | 1.20, 3.00, 1.60 |
| Computer | 2.40, 4.85, 1.80 | 2.85, 5.55, 2.60 |
| Headset, one eye | 3.05, 4.15, 2.10 | 3.05, 4.20, 2.20 |

**It hasn't been timed on a real phone or headset either.** The download grows by 1.1 MB: 0.44 for the site, 0.31 for this kind's foam, 0.34 for the ripples and the noise that all kinds share.

### Real, estimated, invented

- **Real:** the colours of the water and the gravel; where the water turns white and how often; how fast the front runs, how long the white lasts; the shapes of the foam, which are this shore's own.
- **Estimated:** the time between waves; the water's colour where every photo has foam; how high the water stands on the gravel at any moment between its lowest and its highest edge, which were both read off the photos.
- **Invented:** every single wave, and the ripples.

### Is it right?

`check_photos.py` only knows beaches. Counted instead: how much of the water is white, by its distance from the land, in the photos and in six minutes of the app's clock.

| | Gravel pocket, 0.5–3 m | 3–7 m | Boulders on the right, 0.5–3 m | 3–7 m | On the left, 0.5–3 m | 3–7 m |
|---|---|---|---|---|---|---|
| White in the photos, % | 16 | 8 | 22 | 15 | 17 | 10 |
| In the app, moving, % | 8 | 10 | 18 | 12 | 18 | 12 |

Among the boulders it is close. **On the first metres of the gravel the app has half the white of the photos.** A script does this count for any rocky shore now, `check_white.py`; its table is [below](#are-they-right).

## Five more shores

![Five shores. Left: the drone's photos. Right: the app](images/moving-sea-five.jpg)

Left, photos by the drone. Right, the app from the same places. From top to bottom: Pirca del Chango Amaro, Pircas de Amaro, and Pirca 1, 2 and 3 of Caleta Ardiles. Once more the two don't show the same moment.

None of these looks like the cove the boulders' shader was written for. But a spot of water does the same in all of them: it turns white when a wave gets to it, as readily as the photos say, and clears again. What differs is **which picture of the water should be seen moving, and that goes by how close visitors get to it**:

| | What there is | Seen from | The picture that moves |
|---|---|---|---|
| Pirca del Chango Amaro | a sheltered harbour with boats: ripples all over it, a thin white line on the gravel, surf only at the headland | its hill, 50 m away and more | the land's own. On the gravel, one made from several photos |
| Pircas de Amaro | open surf on rocks, half of it white out to a hundred metres; a gravel beach, a small dark cove | a few metres away | calm water made from the photos, with the shapes of the site's own foam |
| Caleta Ardiles, Pirca 1 | a bay between two rocky points, with a small gravel beach | a few metres away | the same |
| Caleta Ardiles, Pirca 2 | that bay again | a hill 38 m above it, 350 m away and more | the land's own out at sea. In the surf, the files of Pirca 1 |
| Caleta Ardiles, Pirca 3 | the open sea; the hill hides the shore | 36 m above it, 440 m away and more | the land's own. There is no surf, and no second file |

### The photo's own water, moving

Calm water made from many photos is an average: it has no ripples, and its rocks are soft. Up close the app's own small waves make up for that. From a hill it looks like fog, and beside it the land's own picture is sharp. So there that one moves: two copies of it drift with the wind, 2.2 m a second, and take turns every 2.4 seconds, so that neither gets far from where it belongs. What is white in it comes and goes with the waves. Rocks and boats that only this picture has stay where they are.

### Foam in the shapes it had

The boulders' foam is a tile of threads, repeated. Over a wide surf that looked like lace from above. Real foam lies there in sheets, patches and streaks tens of metres long, and no two alike. So these two shores have the shapes their foam had at four moments. Each comes from one photo, and from two or three others where that one doesn't look. How readily a spot turns white still says how often it does; the shape says which part of it. Only within some metres of the visitor the net of fine threads is laid over it.

White of this kind also has a colour of its own. From thin foam to thick, its red, green and blue follow three different curves, measured in the site's photos. Where a wave has passed, the water stays milky and green for a while.

### Measured without a film

The drone filmed none of these waters for long enough. Its photos come in series, three to seven seconds apart, and `photo_list.py` says which of them show the same water. From those:

- **How long foam stays** (`surf_lasts.py`). Of the spots at Pircas de Amaro that are white about half of the time, 72 % of the white ones are still white three to five seconds later and 61 % after seven to ten; of the others, 39 and 49 %. At the boulders foam fades by half a spread a second, here by a fifth.
- **Which way small waves run** (`small_waves.py`). One photo only shows the line they run along. Two of them, a few seconds apart, show which way. In deep water waves of one length have one pace, so from one photo to the next each part of the pattern turns by a known angle, and only the right way adds up. In the harbour's best pair that explains 45 to 82 % of the waves of 3 to 6 m, running north-west, and next to nothing the other way round.
- **Where water ends on gravel:** the lowest and the highest line, drawn by hand on photos laid flat.
- **The time between waves is an estimate.** In the harbour a white line on the gravel comes back every 12.7 seconds. In the open surf of Caleta Ardiles a search for any beat between 7 and 24 seconds found none. By eye a set comes about every 15 seconds; 14.6 is what all four places there have.

### From a hill far away

Pirca 2 stands above the bay that Pirca 1 has from close by. So it borrows that one's pictures, the very same file. Three things had to be found for it. The two frames don't fit by satellite position alone: a tilt of 0.2 degrees puts rocks 15 m farther out at this distance, so the pictures are laid by their rocks. Water seen this flat mirrors more sky, so the colour is mixed with that of this site's own photos. And rocks stay those of the land's own picture, pixel by pixel.

The open sea was the harder part. The first version passed every check and hardly moved. **From some 700 m on, waves of a few metres even out within a pixel,** and making them stronger changes nothing. What moves in the real view are waves of 25 to 35 m, and whitecaps. Now both are there. The whitecaps were counted in the photos (`whitecaps.py`): at Pirca 3 about 20 on a square kilometre at any time, at Pirca 2, twelve minutes earlier, 9; 1.5 to 5 m wide, some 1 m high, and only a quarter of the way to white. A crest that breaks stands up, so from there its width and height count, not how far it reaches over the water.

### What they cost

On the same Mac, in milliseconds for one picture, still and moving, from two or three places:

| | Phone's size | Computer | Headset, one eye |
|---|---|---|---|
| Pirca del Chango Amaro | 1.80, 1.65 → 2.05, 2.45 | 4.60, 2.30 → 5.30, 2.80 | 6.05, 2.25 → 6.20, 2.25 |
| Pircas de Amaro | 2.15, 1.15, 1.30 → 2.55, 1.70, 1.75 | 7.70, 2.75, 2.20 → 8.80, 3.10, 2.90 | 6.75, 2.85, 2.00 → 6.90, 3.00, 2.35 |
| Caleta Ardiles, Pirca 1 | 1.85, 1.60, 1.65 → 1.80, 1.95, 2.05 | 4.60, 3.50, 2.45 → 5.50, 4.00, 2.85 | 4.75, 3.60, 2.25 → 4.80, 3.70, 2.45 |
| Caleta Ardiles, Pirca 2 | 2.05, 2.40, 1.40 → 2.15, 3.05, 1.55 | 3.00, 5.65, 1.75 → 3.45, 6.65, 2.50 | 3.80, 6.90, 1.95 → 3.95, 6.95, 2.20 |
| Caleta Ardiles, Pirca 3 | 1.40, 1.35, 2.40 → 1.10, 1.50, 2.55 | 1.70, 1.65, 6.05 → 2.05, 1.95, 6.90 | 2.50, 2.05, 7.50 → 2.40, 2.20, 8.00 |

**None of them has been timed on a real phone or headset.** Each site's own files are between 0.3 and 0.8 MB. The foam's tile and the ripples, which they share, add 0.65 MB; Pirca 3 needs no foam, so 0.34.

### Are they right?

`check_white.py` looks straight down on the page for the length of fourteen waves, lays the site's photos beside it, and counts:

| | Light in the photos (1: white) | In the app | White in the photos, % of the time | In the app |
|---|---|---|---|---|
| Pirca del Rubio Mugre | 0.17 | 0.14 | 8.5 | 5.7 |
| Pirca del Chango Amaro | 0.38 | 0.38 | 16 | 14 |
| Pircas de Amaro | 0.49 | 0.50 | 48 | 43 |
| Caleta Ardiles, Pirca 1 | 0.35 | 0.34 | 22 | 18 |
| Caleta Ardiles, Pirca 2, seen from its hill | | | 20 | 20 |

As light as the photos, and a little less often white. Only the boulders, which came first, are a third short of it.

`check_far_water.py` looks at the open sea: how much lighter and darker neighbouring spots are, in a photo and in the app from the same place, and how much of that moves. At Pirca 3, in %:

| Metres away | 400–700 | 700–1100 | 1100–2000 | 2000–5000 |
|---|---|---|---|---|
| In the photo | 1.7 | 1.5 | 1.4 | 1.4 |
| In the app | 1.9 | 1.6 | 1.2 | 1.0 |
| The part that moves | 1.3 | 1.0 | 0.8 | 0.6 |

Beyond a kilometre the app's sea is calmer than the real one.

### Real, estimated, invented

- **Real:** the colours and the pattern of the water; where it turns white and how often; the shapes of the foam at Pircas de Amaro and Pirca 1; how many whitecaps there are, how large and how bright; which line the small waves run along.
- **Estimated:** the time between waves; the edges of the water on the gravel; the water's colour where every photo has foam.
- **Invented:** each wave, ripple and whitecap: when it comes, and where. The fine threads up close are those of Pirca del Rubio Mugre. The surf that Pirca 2 sees is the one Pirca 1's photos caught up to an hour earlier on the same day.

## What it taught

- **Look at time as a picture.** One line across the waves, frame under frame, shows at a glance whether foam stays or slides. In a film one only feels that something is off.
- **The light was right, and the breakers were wrong.** At every distance the sea was as bright as in the photos, with breakers too long, too thin, and too few near the beach. Counting the white pieces showed it. An average hides what the eye sees first.
- **The cost sat where nobody looked:** not only in the long shader, but in triangles thinner than a pixel, for which the chip works everything out many times over. Ask how large the triangles look before making a shader shorter.
- **What is kept must be finished.** Splats are only sorted and placed for good a moment after the camera has stopped. A picture of them kept too early stayed a little wrong until the next move.
- **No numbers in a picture's transparency.** Safari's engine changes the colours of a picture where it is transparent, by up to 173 of 255. Four fields of noise in one picture became waves in other places. They are plain bytes now.

And the second beach:

- **Another shore is another sea.** Bending the first one's rules until it looked like the second would have taken longer than measuring again.
- **All foam has to move, the picture's own too.** Some was painted into the land, in a corner, round the rocks and at the cove's mouth. It stood still while everything round it moved, and the eye went there first.
- **White at once is a switch.** A breaking piece of wave with square ends looks like a lamp turned on. Foam starts at the crest and spills.
- **What one sees at a slant has a direction of its own.** With the beach's direction for all of it, crests were feathered and twice too tall.
- **What stands in front has to hide.** The foam behind a wave shone through its face, and its mirror image on the wet gravel stood behind its crest.
- **A mesh of the land knows only the land.** Rocks that stand by themselves in the water are splats, and waves ran through them until `cove.py` looked for them there.
- **The check agreed because it looked in the wrong place.** Its first run on this beach found the light right at every distance. It had squeezed photos of 16:9 into 4:3, and laid gravel that is half a metre higher than the sea flat on the water, so each of its bands held a bit of everything. Put right, it found the two flaws above. Look at what a check measures, drawn into the picture, before you believe that all is well.
- **Clean water has no clear limit.** At the cove's mouth nearly all water is mixed with foam. Its "clean" colour came out too pale; without the rule against grey it came out brown, from streaks of rock. There only the darker, bluish part counts.

And the boulders:

- **What nobody sees may lie anywhere. What moves may not.** The dip in the land and the foam among the splats had been there all along. No check had found them, because every check looked at a still picture.
- **What stands still isn't always where the eye puts it.** The last blue streaks at the foot of a rock lay 10 to 20 cm *under* the moving surface and showed through slits in its coarse mesh.
- **Foam has a grain.** The flat beach's sheet of foam is wrong between boulders. The first tile of this shore's own looked brushed: it came from photos taken at a slant, in which threads are smeared. Take photos that look down on it from close by.
- **Between white threads the water isn't clear.** It is milky with air, and stays so for longer than the threads last.
- **Let the photos say where water gets to, and where it never does.** The lowest edge has to follow them into every gap between the rocks. And no triangle may reach from dry gravel to open water: it passes through all heights between, and part of it is under water at any time.
- **Judge foam twice,** from straight above and from the photo's own camera. Each shows flaws that the other hides.

And the five others:

- **Ask first how close anybody gets.** A picture made from many photos is clean and soft. The land's own is sharp and full of one moment's waves. From 50 m the second looks far better, from 5 m the first.
- **Passing every check isn't the same as being alive.** The checks asked whether the far sea jumps, flickers, or has the wrong colour. None asked whether it moves. Now one does.
- **Small waves die of distance.** Before making something stronger, work out how large it is in pixels.
- **Foam repeats only if you let it.** A tile is right for the metres round the visitor, and real shapes for everything beyond.
- **What no photo sees has to keep quiet.** In a channel between rocks, and in a pool behind a ridge, the scripts had guessed white water, and it stood there like a frozen puddle.
- **A neighbour's sea can be borrowed,** as long as it is laid by its rocks and takes on the colours of the new view.
- **Say which numbers are guesses.** The beat of the open surf was looked for and not found.

## Another beach

1. **Ask the owner first.** A yes to one sea isn't one to the next.
2. **Put its photos in order of time and say which kind it is, before anything else.** Rows of surf over sandbars, and an edge that stays: flat. One wave at a time that breaks at the foot of a slope and runs up it: steep. Deep water that turns white among rocks: boulders, and with them every shore in [Five more shores](#five-more-shores). If it is something in between, measure what it does. Don't bend one of the three until it looks about right.
3. **Then look at it from where visitors can stand,** at eye height and from the highest place they get to. How close they come to the water decides which picture of it should move: the table in [Five more shores](#five-more-shores) has the cases, and [the notes](tools/moving_sea.md) the settings that go with each.
4. Write a `place.json` ([the notes](tools/moving_sea.md) say what goes in).
   - *Flat:* run `make_sea.sh` and look at the picture of each step, most of all at `travel.jpg`. Measure the pace and the time between waves in that site's photos. **Both are constants in the code, as they are at Pozo de agua dulce.** If they differ, they have to move into the site's file.
   - *Steep:* `beach_strips.py --plan` for the line along the beach, `beach_strips.py` for where waves break and end, then the photos that show bare gravel and clear water. The waves' numbers go into `place.json`, and from there into the site's file. Then `make_sea.sh`.
   - *Boulders:* `rocks_video.py` if the drone filmed this shore; if not, `photo_list.py`, `surf_lasts.py` and `small_waves.py` get most of it out of the photos. Start from the `place.json` of the place that is most like it. Read the lowest and the highest edge of the water on the gravel off the photos. Then `make_sea.sh`, `still_water.py` on both of the scene's splat files, and `make_sea.sh` again, because rocks are measured on the splats.
5. Tune against the photos: `check_photos.py` for beaches, `check_white.py` for rocks, `check_far_water.py` for the open sea. Then run all the other checks.
6. The file's name goes into the entry, as `movingSea` in `environment.land`; for a steep beach its picture too, as `beach`, for rocks as `rocks`. A site on a hill can name its neighbour's `rocks` there. One that sees only open water has `openSea` instead.
7. Show it to the owner, with a film (`clip.py`) and with photos beside the app.

**When a scene with a moving sea gets a new version of its land, its sea file must be made again.** The file says "this point of the mesh, these triangles", and in another mesh those are others: the waves tear and the ground has holes. `pnpm test` stops such a pair. Without a new file, take `movingSea` out of the entry, and the sea stands still. On a shore of boulders the same holds for new splats: how high the water lies and where rocks stand was measured on them.
