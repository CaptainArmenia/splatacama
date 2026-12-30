# The photographed sea, moving: `tools/moving_sea/`

The folder's own notes: the order of its steps, and what went wrong on the way.

Pozo de Agua Dulce (`pozo-agua-dulce`), 30 Dec 2026, live since that morning (f19c0ef). How it works, what was measured and what is invented: chapter 15 of the app's documentation, `docs/reconstruction/15-moving-sea.md`. The drawing itself is the app's `src/effects/movingSea.ts`. In this folder: the scripts that make the files it needs, and those that check it.

Everything runs from `~/datasets/pircas-work`. Work goes to `moving_sea/`: a folder for each place, `video/` for the measured video, `tiles/` for the three files every site shares.

## A site's file

```sh
bash tools/moving_sea/make_sea.sh moving_sea/pozo-agua-dulce moving_sea/pozo-agua-dulce/pozo-agua-dulce_sea_v1.bin      # all eight steps, half a minute, 3 GB
FROM=travel bash tools/moving_sea/make_sea.sh …                                                                          # from one step on
```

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

They open the page in a browser of their own and reach its objects through `hooks.js`, so any build will do: a local production build with the files on disk, or the live site (`--base https://splatacama.vercel.app`: once, never in a loop). Each runs as `bash tools/moving_sea/browser.sh tools/moving_sea/<check> …`; `<place>` is `moving_sea/pozo-agua-dulce`.

| Question | Command | Good |
|---|---|---|
| Is it the sea of the photos? | `check_photos.py <place> --out <folder>` (65 s) | light by distance within a few hundredths of the photos', white pieces about as long and as thick. **Change nothing in the shader without it** |
| Does it move like a real one? | `check_stack.py <place> out.jpg` | the same slants as in the video's `stack.jpg`: fronts lean, foam hangs down |
| Does anything jump or flicker? | `check_jumps.py <place> --view 0768` | a few blocks that jump by 10 to 20 of 255 are quick crests; more than that is a wave that comes or goes at once. Dots under 1 on average |
| Does it still look the same after a change? | `check_same.py save before <place>`, then `compare` | under 1 of 255 on average |
| Night, fog, another window size, a slow device, less motion, files that don't load | `check_modes.py moods`, `size`, `slow`, `still` (side by side, each with its own browser) | the kept picture is the one a fresh one would be |
| Safari | `check_browsers.py <place> <folder>`, and again with `--query stillsea` | the moving sea adds nothing to the difference between the two |
| A headset | `bash tools/moving_sea/browser.sh tools/vr_shots.py <address> pozo-agua-dulce <folder>/sea "jsfile:tools/moving_sea/hooks.js,yaw:-135,wait:1,jsfile:tools/moving_sea/count_vr.js,shot:a,wait:3,shot:b"` | the sea moves in the session, and the pictures show it: the scene opens looking inland, so the head has to turn 135° to the right |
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
- **`field.py` writes `field.npz` anew:** `along.py` and `travel.py` must follow it.

## Real and made up

Real: the water's colours, where the bars and channels are and how often each is white, how fast the fronts run, the foam's shapes, how it opens and goes. **Estimated:** the water's colour under foam that never clears; the swell's direction and the time between waves, both from one day's pictures; how high the waves stand. **Made up:** every single wave: when it comes, how large it is and where along its crest it breaks (by chance, within the shares measured). Also the look of a front seen from low down, and the ripples. Foam and its fading come from a beach 5 km away.
