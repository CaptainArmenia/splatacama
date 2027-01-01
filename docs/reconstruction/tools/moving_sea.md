# The photographed sea, moving: `tools/moving_sea/`

The folder's own notes: the order of its steps, and what went wrong on the way.

Eight places, three drawings. How they work, what was measured and what is invented: chapter 15 of the app's documentation, `docs/reconstruction/15-moving-sea.md`. This folder has the scripts that make the files they need, and those that check them.

| Place | Kind of sea | Live since | Drawn by |
|---|---|---|---|
| Pozo de Agua Dulce (`pozo-agua-dulce`) | flat beach, lines of surf over bars | 30 Dec 2026 (f19c0ef) | `movingSea.ts` |
| Pirca Las Locitas on the beach (`pirca2-09`) | a cove that ends on a steep beach | 31 Dec 2026 (e28af4c) | `steepBeach.ts` |
| Pirca del Rubio Mugre (`pirca2-11`) | boulders, close by | 31 Dec 2026 (addd21e) | `rockyShore.ts` |
| Pirca del Chango Amaro (`pirca2-03`) | a sheltered harbour, seen from its hill | 1 Jan 2027 (9bd3c6c) | `rockyShore.ts` |
| Pircas de Amaro (`pirca2-05`) | wide open surf on rocks | 1 Jan 2027 (f35a713) | `rockyShore.ts` |
| Pirca 1 of Caleta Ardiles (`pirca2-04`) | a bay with a small gravel beach | 1 Jan 2027 (0ef7e29) | `rockyShore.ts` |
| Pirca 2 of Caleta Ardiles (`pirca2-06`) | the same bay, from a hill 350 m off | 1 Jan 2027 (5a9f14b, f0d1a78) | `rockyShore.ts` |
| Pirca 3 of Caleta Ardiles (`caleta-ardiles-4`) | only open sea, from a hill | 1 Jan 2027 (f732acd, 18a7b43) | `rockyShore.ts` |

All in the app's `src/effects/`; what the drawings share is in `seaParts.ts`.

Everything runs from `~/datasets/pircas-work`. Work goes to `moving_sea/`: a folder for each place, `video/` for the measured video, `tiles/` for the three files every site shares.

## A site's file

```sh
bash tools/moving_sea/make_sea.sh moving_sea/pozo-agua-dulce moving_sea/pozo-agua-dulce/pozo-agua-dulce_sea_v1.bin      # all eight steps, under a minute, 3 GB
bash tools/moving_sea/make_sea.sh moving_sea/pirca2-09 moving_sea/pirca2-09/pirca2-09_sea_v1.bin                        # a steep beach (place.json has a "beach"): other steps, 77 s, 3 GB; it writes pirca2-09_beach_v1.webp beside it
bash tools/moving_sea/make_sea.sh moving_sea/pirca2-11 moving_sea/pirca2-11/pirca2-11_sea_v1.bin                        # boulders (place.json has "rocks"): 40 s, 4 GB; it writes pirca2-11_rocks_v1.webp beside it
FROM=travel bash tools/moving_sea/make_sea.sh …                                                                          # from one step on
```

`make_sea.sh` reads from `place.json` which kind it is, and takes that kind's steps. Made again on 1 Jan 2027 from the first step on, five of the eight are the live files byte for byte: Pirca Las Locitas, Chango Amaro and the three of Caleta Ardiles with a number. The other three differ, because a tool was improved after their file was made: Pozo de Agua Dulce and Rubio Mugre by a trace, Pircas de Amaro by more. Its new file, looked at on the page beside the live one, shows the same pictures and is as white as before (43 % of the time, the photos 48). From `FROM=coarse` on all eight are the same.

The table is the flat beach's; those of the steep one, of the boulders and of the five other shores are below.

It needs the scene's camera positions, clean surface and photo tones (`env2/<scene>/`), its land as the app has it (`env2/app/`), its photos, and a `place.json` in the place's folder. The keys are explained at the top of `place.py`.

| Step | Script | Gives | Look at |
|---|---|---|---|
| 1 | `flat_photos.py` | every photo that shows the sea, laid flat on it, north up: `plan/` | two of them taken a few seconds apart: how far each front came is the waves' pace |
| 2 | `field.py` | how far each place is from the water's edge, and the water's colour without its foam | `field.jpg`: the red line lies on the edge of the water, and there is no white left in the colours |
| 3 | `along.py` | how far along the shore each place is | `along.jpg`: one set of lines runs with the shore, the other square to it. The printed rate is about 1 |
| 4 | `travel.py` | when a wave gets to each place, and which way it runs there | **`travel.jpg`: the red fronts lie along the picture's white bands, and as far apart as they are.** Try other headings: `travel.py <place> 60` |
| 5 | `breaks.py` | how much of the time each place was white in the photos | `breaks.jpg`: the bars pale, the channels dark |
| 6 | `values.py` | all of that for each point of the land's mesh | |
| 7 | `coarse.py`, `simplify_sea.mjs` | a mesh of its own for the sea, with a sixteenth of the triangles | what it prints: how large the triangles look, and how often each pixel is worked out |
| 8 | `pack_sea.py` | the file the app loads | its size: 260 KB |

Where the foam never clears for long, the water's colour under it isn't in any photo. Run it once with `"bars": []`: in the second picture of `breaks.jpg` the water turns paler over the bars. Those distances go into `bars`, and the colour is then carried over from both sides.

Then the name of the file goes into the site's entry (`environment.land.movingSea` in `src/data/landmarks.json`), the pair of names into `SEA_MADE_FOR` in `landmarks.test.ts`, and the file into the bucket (`tools/upload_r2.py`), always under a new number.

**The file belongs to one version of the land.** It names points of that land's mesh by row and column, and triangles by number. When the land is made anew, change `land` in `place.json` and run all of it again, or take `movingSea` out of the entry. With the old file the waves would tear and the land would have holes.

## A cove that ends on a steep beach

Pirca Las Locitas on the beach (`pirca2-09`), live since 31 Dec 2026 (e28af4c). It is another sea, with its own drawing in the app (`src/effects/steepBeach.ts`): no lines of surf over bars, but one wave at a time that comes in green, breaks at the foot of the gravel nearly at once all along, runs up, and slides back over bare wet stones. `place.json` has a part `beach` for it; its keys are explained at the top of `beach.py`, `cove.py` and `beach_pictures.py`.

| Step | Script | Gives | Look at |
|---|---|---|---|
| 1 | `beach_strips.py <place> plan.jpg --plan=-90,20,-100,20` | the land from above with a grid. By hand from it: the beach's line and its start, into `place.json` | the line follows the beach in an even curve, with the sea on its right |
| 1 | `beach_strips.py <place> strips.jpg` | every photo that shows the beach, straightened, in order of time. By hand from them: `low`, `mean` and `high`, where waves break, where most end, where the largest end; then from pairs taken a few seconds apart the waves' numbers | the three lines over photos of one wave. `--heights`: how steep the beach is |
| 2 | `beach_pictures.py <place> <site>_beach_v1.webp` | the bare wet gravel and the water without foam, as one picture | the picture itself; what it prints: how much of the gravel any photo saw bare (here 27 %, the rest is put together from small pieces of it) |
| 3 | `cove.py` | how far each place is from the beach through the water, and from the nearest rock that stands in it | `cove.jpg` |
| 4 | `cove_values.py` | all of it for each point of the land's mesh, and the water's colour without its foam | `clear.jpg`: no white and no brown left in the third picture |
| 5 | `coarse.py`, `pack_sea.py` | as above; the file is 186 KB | |

What went wrong on the way:
- **Foam that is in the land's picture stands still** in a corner, round rocks and at the cove's mouth, while everything else moves. Each point now has a colour without foam, and the picture's own foam comes with each wave and fades.
- **Rocks that stand by themselves are not in the land's mesh.** `cove.py` finds them among the scene's splats.
- **At the mouth nearly all water is mixed with foam.** Taken as it is, the clean colour came out too pale; without the rule against grey it came out brown, from streaks of rock.
- **White at once looks like a switch.** Foam starts at the crest and spills down the face for half a second.
- **A breaker seen at a slant needs its own direction:** with the beach's, crests were feathered and twice too tall.
- **Two things showed through:** the foam behind a wave through its face, and the mirror image on the wet gravel behind crests. The face hides one, the other is only drawn before the wave.
- **The beach goes on past the last photo:** its pictures are mirrored there. Without them the corner behind the boulder was flat blue.
- `views.json` holds lists of numbers. With text in it `check_jumps.py` said that nothing changes at all.
- **`check_photos.py` agreed because it looked in the wrong place:** it took these photos (16:9) for 4:3 and the gravel for as low as the sea. Put right on 31 Dec 2026, after this sea had gone live, it says: right from 2 to 160 m; **too little white on the last metres of a run (3 % against 9 % between 0 and 2 m), and too little foam at the cove's mouth (light .27 against .38, white 3 % against 13 %)**. The second is `stays` in `cove_values.py`, .35 there; about .8 would fit.

The photos for that check, without those in which people stand on the beach: `--photos 0105,0135,0136,0137,0138,0139,0147,0148,0149,0150,0151,0152,0159,0160 --times 100.0,116.4,132.8,149.2,165.6,182.0,198.4,214.8,231.2,247.6` (three minutes; the times are spread over the waves' period).

`clip.py` makes a film of it at the true speed, to show: `bash tools/moving_sea/browser.sh tools/moving_sea/clip.py <address> pirca2-09 out.mp4 "2,2,3.4>-32,-20,-3.2@30" 105 123`.

## A shore of boulders

Pirca del Rubio Mugre (`pirca2-11`), live since 31 Dec 2026 (addd21e), drawn by `src/effects/rockyShore.ts`. No wave is seen coming: the water is deep up to the rocks and turns white among them, holds for some three seconds, and the foam drains away in threads. `place.json` has a part `rocks` for it; its keys are explained at the top of `rocks.py` and `rocks_pictures.py`.

| Step | Script | Gives | Look at |
|---|---|---|---|
| 0 | `rocks_video.py <place> <video> …` | only if the drone filmed this very shore: how fast the white runs, from which way, and how long it lasts. For `waves` in `place.json`, and `course.py` | `video/white.jpg`; the ten best fits it prints |
| 1 | `rocks.py` | when a wave gets to each place; where rocks stand; how high the water really lies, which the painted land doesn't say (it dips under the edge of the splats) | `rocks.jpg`: the red fronts, one a second, reach the shore from the open sea; every rock in the water is orange, and yellow runs round all that stands out of it |
| 2 | `rocks_pictures.py` | the water without foam, the same finer close by with the gravel at the lowest water, how readily each spot turns white, where rocks are | `rocks_pictures.jpg`, `rocks_near.jpg`: no white left in the water, no people, no water on the gravel |
| 3 | `rocks_values.py` | all of it for each point of the land's mesh | |
| 4 | `coarse.py`, `pack_sea.py` | as above; the file is 326 KB | |
| 5 | `still_water.py <place> <file.splat> <out.splat>` | **the scene's splats without the photos' own sea.** For the computer's file and the light one, each under a new version name. Then `"splats"` in `place.json` names the new file, and steps 1 to 4 again: rocks and heights are measured on it | `--pic`: what goes, in red. No rock and no stone in it |

By hand, read off the photos: the lowest and the highest edge of the water on each pocket of gravel (`gravel.pockets`), and which photos show it bare, the best first (`gravel.photos`). `rocks_foam.py` made the foam's tile, `sea_foam_rocks_v1.webp`; another shore of boulders can take it over.

**The file fits one version of the land and one of the splats.** With new splats run it again.

What went wrong on the way:
- **Foam and blue water were among the splats,** at the feet of the rocks. While the sea stood still nobody noticed. Under moving waves they hung in the air, counted as rock, and kept the foam away.
- **Some of them lay under the moving surface** and still showed, as a comb of blue streaks: between the points of its coarse mesh the water dips a few centimetres. What lies under it is judged by the rocks' colours now, not by the stones' looser ones.
- **Lone rocks drowned** when the water hid everything under it. Round them it doesn't.
- **The lowest edge of the water was drawn too straight:** it has to follow the photos into every gap between rocks.
- **A triangle from dry gravel to open water** passes through all heights between, so part of it was always wet. There is none now.
- **Wet gravel from several photos had several colours.** They are evened out by the wet gravel two photos both show close by, not by the dry.
- **Blurry gravel splats came through the water as pale shards.** They go; the picture under them shows the same gravel, and sharper.
- **The first foam looked brushed:** photos taken at a slant smear its threads. From close by it needs small bubbles too: the same tile at a quarter of its size.

`check_photos.py` doesn't know this kind; `check_white.py` does (below). What was counted before there was one, over six minutes of the app's clock: how much of the water is white, 0.5 to 3 m and 3 to 7 m from the land. Photos: gravel pocket 16 and 8 %, boulders on the right 22 and 15, on the left 17 and 10. The app: 8 and 10, 18 and 12, 18 and 12. **So the first metres of the gravel carry half the white they should.**

There are people in some of its photos: `NOTES.md` in the place's folder says in which. Keep them out of the foam's tile, of the pictures and of the documentation.

## Five more shores with the same drawing

`rockyShore.ts` has carried every shore built since. What changes from one to the next is how much of the water visitors can see, from where they can stand, and so **which picture of it counts**. Look at that first, in the scene, at eye height and from the highest place they can reach.

| What visitors see | Here | The picture that counts | `place.json`, part `rocks` |
|---|---|---|---|
| surf among rocks, a few metres away | Rubio Mugre | the water without foam, made from the photos, at 4 cm a pixel; foam from a tile | `near`, `gravel` |
| a harbour, from 50 m and more | Chango Amaro | the land's own, far sharper than the made one: it drifts, and what is white in it comes and goes. The made one only on the gravel | `whites` 9, `painted`, `only_gravel`, `over`, `line`, `still`, `calm` |
| wide open surf, near and far | Pircas de Amaro, Pirca 1 of Caleta Ardiles | the made one, with the shapes its foam had at four moments, put together from a dozen photos | `foams`, `near` as a list, `surf`, `white_from`, `water_from`, `coves`, `painted` "still", `course`, `calmer`; in `sea`: `white`, `milky`, `stones` |
| a shore hundreds of metres below, which another site has from close by | Pirca 2 of Caleta Ardiles | the land's own on the open sea, the neighbour's file in the surf | `from_afar`, `of`; in `sea`: `tone`, `flat`, `whiter`, `caps` |
| open water and nothing else | Pirca 3 of Caleta Ardiles | the land's own | `from_afar`; in `sea`: `caps`. No second file: the app's entry says `openSea` |

Each key is explained at the top of the script that reads it: `rocks.py`, `rocks_pictures.py`, `rocks_values.py`, `far_sea.py`. Those in `sea` go straight into the file, and `src/effects/rockyShore.ts` says at its top what each does.

### From photos alone

None of these five has a video that shows its waves for long enough (the only one, of Pirca 1, lasts 31 seconds). What it took instead:

| Question | How | For |
|---|---|---|
| which photo shows which water, and when | `photo_list.py <place>`: a line for each photo, in order of time | `water`, `foams`, `gravel.photos`. None that looks into the sun |
| when waves come | by eye, in a series of photos a few seconds apart. Looking for a beat in how white each place is found none in open surf | `waves.period` |
| how fast they come in, and which way | `flat_photos.py`, then two photos a few seconds apart: how far each front came | `waves.near`, `far`, `towards` |
| how long foam stays | `surf_lasts.py <place>` | `course` |
| which way the small waves run, how strong they are | `small_waves.py <place> <photos> --at "e,n …"` | `sea.ripples`, `contrast`, `skew`, `drift` |
| how light and how blue foam is there | the colour that goes with each light in the surf; it follows one curve from thin to thick foam | `sea.white`, `milk` |
| where the water ends on gravel | drawn by hand on photos laid flat, each line with the sea on its left | `gravel.pockets` |
| how many whitecaps, and how large | `whitecaps.py <place> <photo>`. A quarter of its hits are rocks: look at its sheet | `sea.caps` |

### What went wrong on the way

A harbour from its hill:
- **The made picture was far too soft from there.** Averaged from many photos, it has no small waves and blurred rocks. The land's own, taken from where visitors stand, moves well enough: two copies of it drift and take turns, 2.4 seconds each.
- **What lies behind a hill, an island or a boat was laid on the water.** `hills` leaves it out of each photo.
- **The motorboat's wake and the sun's glare drifted.** `calm` for the one, `still` for the other.

Wide surf:
- **A tile of foam looks like lace from above,** and noise like popcorn. The shapes real foam had at four moments don't. Each comes from one photo, and from two or three more where that one doesn't look.
- **Foam had the wrong colour.** In thick surf its light and its three colours follow curves of their own (`sea.white`), and where a wave has passed the water stays milky and green for a while (`milk`, `milky`).
- **The page was whiter at the shore than the photos,** as what the app adds there and the shapes themselves count twice: `calmer`.
- **A pool no photo sees** became a frozen puddle: there the land's own picture stays (`unseen`), or the made one counts (`calm`).
- **Streaks in the far surf,** along the lines of sight of a few photos from one side: `even`.

From a hill far off:
- **The sea hardly moved.** From some 700 m on, waves of a few metres even out within a pixel, and making them stronger changes nothing. Two more sets of 25 to 35 m and the whitecaps did it.
- **A crest that breaks stands up.** Seen flat its width and height count, not how far it reaches over the water.
- **Taken from close by, the neighbour's water has another colour** than from a hill: `tone`, and `flat` mixes in the colour seen from here.
- **The same rocks lie 15 m farther out** in the other site's frame. 0.2 degrees of tilt are enough for that: fit `of.at` by the rocks, not by the satellite positions.
- **The swell was three times too strong.** What a beach needs is far too much for a sea one sees for kilometres.

For all of them:
- **The light on the swell had a hard line** that moved with each wave. A wave comes up to 2.5 seconds later than its hour, and the drawing went on to the next one on the hour. Both are shaded now.
- **A cut across the coarse mesh shows.** Where its triangles change from one picture to the other within a pool or a rock, it drew zigzags and stripes. Rocks are told per pixel now, from the land's own picture.
- **Everything has to come round.** The app's clock starts anew after five hours; `pack_sea.py` refuses a pace that wouldn't fit into it.

## The video, and the three files every site shares

Only to measure another video, or to change the foam. All with `tools/uvp.sh`:

| Script | What it does |
|---|---|
| `video_cameras.py <video> moving_sea/video` | takes frames out of the video and finds where each was taken from, the scale and the plane of the beach. `video.json` says which seconds; its keys are at the top of the script |
| `video_waves.py moving_sea/video` | `stack.jpg`: one line across the waves, frame under frame, and a table: how much of the water is under foam, by the seconds since the front passed |
| `foam_tile.py moving_sea/video` | 24 m of real foam as a height field that repeats without a seam |
| `tiles.py moving_sea/video moving_sea/tiles` | packs `sea_foam_v1.webp`, `sea_ripples_v1.webp`, `sea_noise_v1.bin`. The same input gives the same bytes |

The video is the drone's `DJI_0391.MP4` of 21 November 2026, taken 28 to 41 m over a beach about 5 km north-west of the well.

## Checks

They open the page in a browser of their own and reach its objects through `hooks.js`, so any build will do: a local production build with the files on disk, or the live site (`--base https://splatacama.vercel.app`: once, never in a loop). To try a change in the drawing of a rocky shore without building the app, `node tools/moving_sea/sea_shader.mjs <app folder> <sea file> shader.txt` writes the pixel shader it would use, and every check takes that one when started with `SHADER=shader.txt` before it. `SEA=<folder>` does the same for a new sea file that is nowhere yet: what lies in the folder under the name of one of the app's files is loaded in its place. Each runs as `bash tools/moving_sea/browser.sh tools/moving_sea/<check> …`; `<place>` is `moving_sea/pozo-agua-dulce`.

| Question | Command | Good |
|---|---|---|
| Is it the sea of the photos? | `check_photos.py <place> --out <folder>` (65 s; on a steep beach name the photos, `--photos`, a dozen or more from different seconds of a wave; only for the two beaches) | light by distance within a few hundredths of the photos', white pieces about as long and as thick. **Change nothing in the shader without it** |
| The same on a shore of rocks | `check_white.py <place> --sheet out.jpg` (30 s; for a site on a hill `--from <photos> --surf=w,e,s,n --clear=w,e,s,n`, from where these were taken) | white as often as in the photos, by metres from the shore. Within about a fifth is as good as it got |
| Is the open sea as lively as in a photo? | `check_far_water.py <place> <photo> … --sheet out.jpg` (20 s) | as much fine contrast at each distance, and a part of it that moves |
| Does it look like the photo? | `shots.py <address> <site> out.jpg photo:0176 --times 101,104` | the photo beside the page, from the same camera |
| Does it move like a real one? | `check_stack.py <place> out.jpg` | the same slants as in the video's `stack.jpg`: fronts lean, foam hangs down |
| Does anything jump or flicker? | `check_jumps.py <place> --view 0768` | a few blocks that jump by 10 to 20 of 255 are quick crests; more than that is a wave that comes or goes at once. Dots under 1 on average |
| Does it still look the same after a change? | `check_same.py save before <place>`, then `compare` | under 1 of 255 on average |
| Night, fog, another window size, a slow device, less motion, files that don't load | `check_modes.py moods`, `size`, `slow`, `still` (side by side, each with its own browser) | the kept picture is the one a fresh one would be |
| Safari | `check_browsers.py <place> <folder>`, and again with `--query stillsea` | the moving sea adds nothing to the difference between the two |
| A headset | `bash tools/moving_sea/browser.sh tools/vr_shots.py <address> pozo-agua-dulce <folder>/sea "jsfile:tools/moving_sea/hooks.js,yaw:-135,wait:1,jsfile:tools/moving_sea/count_vr.js,shot:a,wait:3,shot:b"` | the sea moves in the session, and the pictures show it: the scene opens looking inland, so the head has to turn 135° to the right |
| Does the live page have it? | `check_live.py <site> out.jpg <view>`, once, three to four minutes after the push | the new files are asked for, nothing in the console, and it moves |
| What does it cost? | `check_cost.py computer <place>`, `phone`, `headset`, one after the other, with nothing else running | compares two versions on this machine. **It says nothing about a real phone or headset** |

## What to know

- **Compare by distance from the shore, and count the pieces.** The light agreed with the photos at every distance while the breakers were too long, too thin and too few near the beach. The table of white pieces showed it.
- **Name what you measured.** One comparison said the moving sea was too dark: it had opened the page with the still one.
- **Near the shore waves come twice as often as far out.** The bars set small ones free between the large ones, in pieces of some 20 m.
- **What is thinner than a pixel has to count by how much of the pixel it covers,** or crests far off become rows of dots that switch on and off.
- **Far off, a pixel is many metres of sea.** Three points of it, evened out, are enough; five weren't better.
- **The cost was in the triangles, not in the pixels one sees.** The land's mesh is slivers over the sea, 4 × 0.5 pixels in a headset, and a graphics chip works in blocks of 2 × 2 pixels, whole ones for each triangle.
- **What is the same for all pixels is worked out once a picture, in JavaScript.**
- **No numbers in a picture's transparency.** Safari's engine changes the colours of a picture where it is transparent, by up to 173 of 255. The noise is plain bytes now.
- **A slow device's kept splats were a little wrong.** They are only placed for good once the camera has rested, so the page lets them settle before it draws nothing but the sea.
- **In a headset the splats are drawn straight into its picture.** A timing that keeps them apart, as on the page, is wrong there.
- **Near the edges of a photo the drone's pictures are more than half a stop darker.** Water measured there is too dark.
- **Of two photos of one place, one may show people the other doesn't.** Look at a crop at its full size before it goes into a picture, the foam or the documentation.
- **`field.py` writes `field.npz` anew:** `along.py` and `travel.py` must follow it.

## Real and made up

Real: the water's colours, where the bars and channels are and how often each is white, how fast the fronts run, the foam's shapes, how it opens and goes. **Estimated:** the water's colour under foam that never clears; the swell's direction and the time between waves, both from one day's pictures (at Caleta Ardiles the time was read off by eye); how high the waves stand. **Made up:** every single wave: when it comes, how large it is and where along its crest it breaks (by chance, within the shares measured), and every ripple and whitecap. Also the look of a front seen from low down, and the ripples. Foam and its fading come from a beach 5 km away.
