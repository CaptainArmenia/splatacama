# 7. The finished files: thinning, and the versions for each device

The whole scene, joined and stamped, has 3 to 5 million splats. Visitors get at most two million on a computer (three where the place needs it) and one million on phones and headsets. How they are chosen decides whether anyone notices.

**Thin once, at the very end**, after the near ground and the surroundings are both in. Every thinning loses a little, and what it leaves can't be thinned well again.

## Which splats go: `near_keep.py`

By what visitors would notice, nothing else. Every other rule was tried and opened something: by size or distance from the middle, the ground 31 to 50 m out; by pixels covered, a headland of small discs; by rings of distance, the rocks at 100 m.

1. **512 pictures** are drawn from everywhere the app lets a camera be. In each, a splat weighs what the picture would change without it: the pixels it fills times how different what lies behind it looks.
2. **Every spot of 2 m gives up the same share** of its weight. Far out, what goes is merged into its nearest like neighbour. What is hidden in all 512 is thinned to larger splats, never taken away: it was visible in the 513th.
3. **What turns out to be missing comes back.** Two or three splats lying over each other could each be spared, but not all of them. Whole and thinned are compared from places of their own, and the splats that covered the difference return.
4. **The near ground is scanned for pits**, from straight above and sixteen sides, 5 mm a pixel, as far out as a camera comes. No sample of viewpoints gets close to every square metre: a trail was full of dark pits 2 to 5 cm wide while the check from 256 places said all was well. A ravine that people look into from its edge has to be scanned as well (`--pits-at`, `shore.pits`).
5. **256 new views** compare whole and thinned. **This line decides**, because these views had no part in the choice.

| Blocks more than 12 grey levels off, from the 256 views | Verdict |
|---|---|
| up to 0.6 % | as good as the whole |
| 1 to 2 % | look closely at walls and bushes |
| above 2 % | give it more splats (`shore.total`) and thin again (the tool's own rule, below, let it through) |

Dry stone walls and bushes are all edges, seen from close by. Those scenes keep 2.4 to 3.4 million; the others look the same at 1.99. A wide plain of tufts and stones made of splats is another such case: at the first Ña María pirca seven million cut to two were still 9.2 grey levels off after the first round of the refit (below), cut to three only 3.9, and 0.34 % of the blocks at the end.

The tool notices this by itself (`--most`; in `far_ground.py` the setting `total_most`, 3,400,000). Before its last round it knows how much every spot has lost in its worst view, and after its last scan how much of the near ground is still off. On nine files of five scenes, those that came out well had lost at most 6 % and were off in at most 5 % of the scan; those that came out grainy began at 8 % and 7 %. Past 8 % or 6 % it begins again with as many splats as its own curve asks for. The plain round the Cactus, 7.36 million splats: at 1.99 million 10.6 % lost and 6.7 grey levels off in the first round of the refit, at 3.1 million 3.0 % and 1.9, and at the end no block more than 12 off. Phones get no more than their million.

## What went is made up for: `near_refit.py`

Taking splats out changes a picture even when each one was all but hidden: a white shell under red leaves shines by itself once the leaves are gone. A red trail turned white that way. So the whole scene is drawn from 200 tiles of the near ground and 140 visitors' places, up to four times as fine and averaged, as a camera would see it; then the thinned one from the same places as the app draws it; and the difference is shared out among the splats that show there, a little to each one's colour, opacity and size. From places it had never seen, 0.7 % of a visitor's picture was more than 12 levels off instead of 9.6 %.

Behind each view stands another random colour, so that no splat learns to be a little transparent instead of a little darker. The colours are fitted to the whole scene's own colour, never to what lies behind it: before that, grey rock got purple edges.

About 14 minutes for the choice and 6 for the refit at four million splats; up to 9 GB, 14 for three million that stay.

## After thinning

These run by themselves at the end of `far_ground.py`:

| Tool | What it takes care of |
|---|---|
| `lone_mix.py` | Small rocks in the sea put back whole: thinned, the water showed through them |
| `sky_crumbs.py` | What hangs in the sky and touches nothing, seen from ninety places |
| `near_crumbs.py` | Loose bits near the middle, each held against the photos with and without |
| `light_crumbs.py` | What only the phone's file has. It is trained and joined by itself, and has flaws of its own |
| `near/far/closegaps.py` | Small gaps in the ground within 18 m that no photo looks into. The painted land lies deep there and is nearly black, so the page showed black holes. Ground from right beside each gap is copied in, piece by piece (invented). Pits, a well's mouth, cracks between walls and water stay open; name a real hole in `shore.gaps`, `--not="e,n,r"`. Look at `shore/<scene>/gaps.jpg` |
| `near_plug.py` | Pale specks in dark faces. Thinning opens them again, so run it once more on the thinned file with the whole one in the live model's place |

## Phones and headsets

- **They get their own training** from fewer, larger discs (`thin` 1.5 to 2.0 times the spacing). Cutting the computer's file down to a million drops the near ground.
- The headset uses the phone's file. Someone wearing it looks outward, which nobody does on a page: `near/far/headset.py` measures that. Look at its worst places in the app before believing them; it draws no painted land behind the splats.
- Always look at the phone's pictures as well. Several flaws showed only there: every rock beyond 270 m missing, a grey ball over the surf.

## How the app draws small splats

The app makes every splat 0.3 pixel² larger. Whether it also makes it fainter decides how a scene looks from far off:

- **Faded** (no `plainBlur` in `landmarks.json`): fainter by as much as it grew. The average is right from any distance. For everything trained by `near_fit.py`, whose discs carry the photos' own 0.3 pixel² in their size, and were refitted after thinning. Every scene finished since 28 December 2026. (The ones before it are still drawn plain although they have chapter 5: Meteorito, Pircas de Amaro, Pirca 3 of Caleta Ardiles. [12-scenes.md](12-scenes.md) says which.)
- **Plain** (`"plainBlur": true`): opacity unchanged. From farther away than the photos, small splats come out many times too large and drown what lies under them: pale and grainy from high up. Only for models straight from msplat or Brush, which need it from close by.

Against the photos, at an eighth of their size: plain 20.2 grey levels off, faded 10.1. At the photos' own size both 16.5.

## Files and sizes

```sh
bash near/pack3.sh <site>_land_<version>            # up to 2,000,000 splats
TREE=1 bash near/pack3.sh <site>_land_<version>     # above
```

Up to two million splats a computer's file takes 9 bytes each (about 18 MB) and is sharp at once. Above that it needs a tree for drawing by level of detail: 16 bytes each, sharp some four seconds later, and the app draws at most two million at a time anyway. A page picture of a file with more than two million therefore isn't the whole truth; add `&lod=6000000` in the trial app to see all of it.
