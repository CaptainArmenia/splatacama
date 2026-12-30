# 7. The finished files: thinning, learning, and the versions for each device

The whole scene, joined and stamped, has 3 to 9 million splats. Visitors get at most two million on a computer and one million on phones and headsets. Which ones those are, and what they learn afterwards, decides whether anyone notices.

**Do it once, at the very end**, after the near ground and the surroundings are both in. Every thinning loses a little, and what it leaves can't be thinned well again. The step `thin` of `far_ground.py` does it in this order:

1. The whole file gets its small repairs ([below](#small-repairs)). Both files learn from it, so each repair reaches both.
2. `near_keep.py` chooses two million splats of it for computers, and one million of the lighter file for phones and headsets.
3. `near_student.py` lets both learn to look like the whole one.
4. `near/far/giveback.py` gives spots that came out of the learning worse than they went in their splats from before.
5. `near/far/skyline.py --whole` gives the computer's file the whole one's own far crests back.
6. Loose bits are looked for once more in both.

## Which splats stay: `near_keep.py`

By what visitors would notice, nothing else. Every other rule was tried and opened something: by size or distance from the middle, the ground 31 to 50 m out; by pixels covered, a headland of small discs; by rings of distance, the rocks at 100 m.

1. **512 pictures** are drawn from everywhere the app lets a camera be. In each, a splat weighs what the picture would change without it: the pixels it fills times how different what lies behind it looks. **In the shade fewer grey levels count as much** (15 make as much where the picture is at 40 as 32 do in the sun): the stones of a shaded wall are all within 20 levels of each other, so by plain levels they went first, and the dark behind them showed as blotches.
2. **Every spot of 2 m gives up the same share** of its weight. Far out, what goes is merged into its nearest like neighbour. What is hidden in all 512 is thinned to larger splats, never taken away: it was visible in the 513th.
3. **What turns out to be missing comes back.** Two or three splats lying over each other could each be spared, but not all of them. Whole and thinned are compared from places of their own, and the splats that covered the difference return.
4. **The near ground is scanned for pits**, from straight above and sixteen sides, 5 mm a pixel, as far out as a camera comes. No sample of viewpoints gets close to every square metre: a trail was full of dark pits 2 to 5 cm wide while the check from 256 places said all was well. A ravine that people look into from its edge has to be scanned as well (`--pits-at`, `shore.pits`).

About 25 minutes for nine million splats, 14 for three and a half; up to 9 GB.

## Then they learn to look like the whole one: `near_student.py`

Splats that were chosen still stand where a file four times as large needed them. Here they may move, turn and change their shape, size, colour and opacity, and those that hardly show are put to use where most is missing. The teacher is the whole finished scene, drawn from where the app lets visitors be. No photo takes part, so every repair stays and nothing new comes in.

Measured from 128 places that had no part in it (grey levels a pixel; blocks of 8 pixels that are off by more than 12 and 25 levels):

| File | Splats | Grey levels off, a pixel | Blocks over 12 | Blocks over 25 |
|---|---|---|---|---|
| El aguilucho, 9 million, for computers: chosen | 2.0 million | 8.8 | 14.8 % | 2.4 % |
| … and learned | 2.0 | **4.5** | **1.7 %** | **0.19 %** |
| for comparison: chosen and refitted, as before | 3.4 | 4.3 | 1.5 % | 0.18 % |
| its file for phones: chosen and refitted | 1.0 | 9.5 | 11.6 % | 2.4 % |
| … and learned | 1.0 | **6.3** | **4.3 %** | **0.73 %** |
| Pirca 2 of Caleta Ardiles, for phones: chosen and refitted | 1.0 | 8.9 | 6.7 % | 0.93 % |
| … and learned | 1.0 | **5.8** | **2.0 %** | **0.18 %** |
| Pirca 2 of Caleta Ardiles, for computers: chosen from its 3 million | 2.0 | 4.4 | 2.6 % | 0.24 % |
| … and learned | 2.0 | **3.4** | **0.36 %** | **0.024 %** |

Close by it is better than the larger file: scanned from above and from all sides, within 12 m of El aguilucho's middle, 0.6 to 2.3 % of the blocks are more than 12 levels off, with 3.4 million that hadn't learned 2.1 to 3.2 %; on phones 2.5 to 8 % instead of 17 to 26 %.

So the computer's file stays at two million, and phones get a clearly sharper picture for the same download. 15 minutes for two million, 7 for one, up to 11 GB, alone on the graphics chip.

**It must not take from where it is needed.** The first files it made looked right in every test and had lost whole fields: behind El aguilucho's hill, and 35 to 90 m from Pirca 2 of Caleta Ardiles, the ground had dissolved into blobs. Those places show in few of 448 random views; only a third of the views was asked each time which splats hardly show; and what hardly showed was taken, down to the last one. The test views, as random as the others, had nothing to say about it. Since then:

- The training views are chosen: half of them as visitors stand, the others so that between them they show every place at its best twice, out of 1,400 visitors' views, 200 of a headset's, and the near ground piece by piece from above and from eight sides.
- All of them are asked what hardly shows, in turn.
- Beyond the near ground a splat is free only if it shows far less than its own neighbours do. A field made of a few large discs keeps them all.
- No spot of 2 m loses more than a third of its splats, and beyond 90 m nothing moves at all: a crest's splats are small on the page.
- At the end the ground is looked at from above and from four sides, out to 90 m, before and after. **Look at `shore/<scene>/learn_ground.jpg` and `learn_light_ground.jpg`** (whole, after, what is off), and at the places the log names under "LOOK, worse than before".

**Small spots could still be emptied.** The limit of a third used to count places 4 to 8 m wide. Inside one of them, 57 m from the middle of Pirca 2 of Caleta Ardiles, a spot of two metres had gone from 81 splats to 7, and the painted land showed in a hole, on computers and on phones. The limit counts spots of 2 m since then, and afterwards `near/far/giveback.py` compares the ground from above, before and after, in squares of 25 cm. Where it came out worse than it went in, the splats from before come back, and as many of the least others go. There that was 187 spots, 247 m². Of the ground out to 90 m, 0.22 % was more than 25 grey levels off before the learning, 0.89 % after it and 0.45 % with those spots given back; in the phone's file 1.70, 2.17 and 1.47 %. Eleven seconds. Look at `shore/<scene>/given.jpg` and `given_light.jpg`.

Two more things it has to get right. The app makes small splats fainter than the trainer does, so before each step each splat gets the opacity the app would draw it with in that view. And behind each view stands another random colour, so that no splat learns to be a little transparent instead of a little darker.

## Then the far crests: `near/far/skyline.py --whole`

The choice goes by what a page shows, and there a crest 185 m off is ten pixels high. El aguilucho's file kept a third of its splats and half of its detail: a ridge full of small holes with the sky in them. Learning leaves everything beyond 90 m alone, so it stayed that way, and no number said so. The eye goes there first all the same, because behind it is the sky.

So the farthest splats (`--ring`, 45,000; there from 150 m on) are the whole file's own again, and so are those of nearer places that are blurred in the thinned file only. As many of the smallest others go as the limit asks for; no scan of the near ground could measure that loss. 46 seconds. Fitting colour and size of the few that were left was tried first: the holes closed, and the crest came out softer than with them.

`near/far/skyline.py <scene> <file>.splat --land <version>` measures it. Run it on the finished file, not only on the whole one.

## Where a file doesn't learn: `near_refit.py`

The phones' file starts from it, and both files end with it where `shore.learn` is null. Taking splats out changes a picture even when each one was all but hidden: a white shell under red leaves shines by itself once the leaves are gone. A red trail turned white that way. So the whole scene is drawn from 200 tiles of the near ground and 140 visitors' places, up to four times as fine and averaged, as a camera would see it; then the thinned one from the same places as the app draws it; and the difference is shared out among the splats that show there, a little to each one's colour, opacity and size. They stay where they are. From places it had never seen, 0.7 % of a visitor's picture was more than 12 levels off instead of 9.6 %. The colours are fitted to the whole scene's own colour, never to what lies behind it: before that, grey rock got purple edges.

Without the learning two million aren't enough everywhere: dry stone walls and bushes are all edges, seen from close by, and so is a wide plain of tufts and stones. `near_keep.py` notices that by itself (`--most`; setting `total_most`, 3,400,000) and begins again with more. Its last lines compare whole and thinned from 256 new views, the second one with dark places counted by contrast:

| Blocks more than 12 grey levels off | Verdict |
|---|---|
| up to 0.6 % | as good as the whole |
| 1 to 2 % | look closely at walls and bushes |
| above 2 % | give it more splats, or let it learn |

The scenes of 28 to 30 December 2026 were made that way and have 2.4 to 3.4 million splats, 45 to 58 MB. [12-scenes.md](12-scenes.md) says which.

## Small repairs

These run by themselves, first on the whole file, then on both finished ones:

| Tool | What it takes care of |
|---|---|
| `sky_crumbs.py` | What hangs in the sky and touches nothing, seen from ninety places |
| `near_crumbs.py` | Loose bits near the middle, each held against the photos with and without |
| `near/far/closegaps.py` | Small gaps in the ground within 18 m that no photo looks into. The painted land lies deep there and is nearly black, so the page showed black holes. Ground from right beside each gap is copied in, piece by piece (invented). Pits, a well's mouth, cracks between walls and water stay open; name a real hole in `shore.gaps`, `--not="e,n,r"`. Look at `shore/<scene>/gaps.jpg` |
| `lone_mix.py`, `lone_swap.py` | Small rocks in the sea put back whole after the choice: thinned, the water showed through them |
| `light_crumbs.py` | What only the phone's file has. It is trained and joined by itself, and has flaws of its own |
| `near_plug.py` | Pale specks in dark faces. By hand, on the thinned file, with the whole one in the live model's place |

## Phones and headsets

- **They get their own training** from fewer, larger discs (`thin` 1.5 to 2.0 times the spacing). Cutting the computer's file down to a million drops the near ground. Then their million learns from the whole file, as above.
- The headset uses the phone's file. Someone wearing it looks outward, which nobody does on a page: `near/far/headset.py` measures that. Look at its worst places in the app before believing them; it draws no painted land behind the splats.
- Always look at the phone's pictures as well. Several flaws showed only there: every rock beyond 270 m missing, a grey ball over the surf.

## How the app draws small splats

The app makes every splat 0.3 pixel² larger. Whether it also makes it fainter decides how a scene looks from far off:

- **Faded** (no `plainBlur` in `landmarks.json`): fainter by as much as it grew. The average is right from any distance. For everything trained by `near_fit.py`, whose discs carry the photos' own 0.3 pixel² in their size, and that was refitted or has learned after thinning. Every scene finished since 28 December 2026. (The ones before it are still drawn plain although they have chapter 5: Meteorito, Pircas de Amaro, Pirca 3 of Caleta Ardiles. [12-scenes.md](12-scenes.md) says which.)
- **Plain** (`"plainBlur": true`): opacity unchanged. From farther away than the photos, small splats come out many times too large and drown what lies under them: pale and grainy from high up. Only for models straight from msplat or Brush, which need it from close by.

Against the photos, at an eighth of their size: plain 20.2 grey levels off, faded 10.1. At the photos' own size both 16.5.

## Files and sizes

```sh
bash near/pack3.sh <site>_land_<version>            # up to 2,000,000 splats
TREE=1 bash near/pack3.sh <site>_land_<version>     # above
```

Up to two million splats a computer's file takes 9 bytes each (about 18 MB) and is sharp at once. Above that it needs a tree for drawing by level of detail: 16 bytes each, sharp some four seconds later, and the app draws at most two million at a time anyway. A page picture of a file with more than two million therefore isn't the whole truth; add `&lod=6000000` in the trial app to see all of it.
