# Thinning, phones and headsets, the app's files, publishing

Chapters 7 and 10. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/near_keep.py

```text
near_keep.py <scene> <in.splat> <out.splat> --total 1990000 [--most 3200000] [--rounds 0] [--views 96] [--look 512] [--again .22] [--pits 17] [--check
256] [--land v6] [--even .005] [--to 48] [--merge 10] [--pic out.jpg] [--always e,n,r[,below what height];...] Brings a joined scene down to --total
splats by what visitors would notice.
  --most    --total is too few for a plain full of small tufts and stones, and nobody sees it before the scene is finished. So: if the places had lost
            more than 8% in their worst view before the last round, or the last scan is still off by
            more than 25 levels in more than 6% of its pixels, it begins again with as many as its own curve asks for, up to --most. Measured on nine
            files of five scenes (29 Dec 2026): above those marks the first round
            of colours began 6 to 10 grey levels off the whole scene, below them 2 to 4. The Cactus's plain with 1.99 million: 10.6% lost, 10.3% of
            the scan, 6.7 levels off; with 3.1 million 3.0%, .7% and 1.9 levels. Not for phones: a million is their limit.
  --look    so many views from everywhere the app lets the camera be (visitor.limits: the site's own `view` in landmarks.json, from eye height over
            the ground up to straight above, all ways round) are drawn by the processor. In each,
            a splat weighs what the picture would change without it: the pixels it fills times how different what lies behind it looks (32 grey levels
            = 1), plus a tenth of its pixels, all as m2 at its own distance, so that near and
            far views count alike. In the shade fewer levels make as much: 15 where the picture is at 40 (dim(), since 30 Dec 2026). Until then stones
            in shaded walls went first, for they are all within 20 levels of each other, and the dark behind them showed as blotches; the check, in
            levels as well,
            didn't see it. It has a line of its own for that now: `dark places counted by contrast`. Its weight is the fourth-power mean over the
            views: what shows fully in three of them counts nearly as much as what shows in a hundred.
  places    of 2 m, farther out 7% of the distance: each gives up the same share of its own weight. What shows from no particular place (from above
            and four sides, within --to metres) counts a little too.
  --views   of the looks, so many are drawn again after each round: those that between them show every place at its best, twice if they can. A place
            that has lost more than the others there, in its worst view, is spared from then on.
  unseen    outside the visitors' circle (and --merge metres more), what lies behind something in every look (the foot of a rock just behind the
            plain's edge: hidden in 512 looks, a hole in the 513th) is thinned first, to one splat in
            four or so, grown to cover for the rest, and then left alone. "Hidden" is less than a quarter of it in a single look: soft edges let a
            little through, and a splat that showed by a trace weighed next to nothing and went.
  --merge   metres outside the visitors' circle from where on a splat that goes becomes part of the nearest one like it that stays (splat_merge.py),
            if it showed: no gap opens. (Everything merged, near ground too: blurred by a tenth.)
  --again   the rounds take away so much more than they must, and what turns out to be missing gets that room back in seven helpings, for two or three
            splats that lie over each other could each be spared, but not all of them:
            three times whole and thinned are drawn from 192 visitors' places of their own, and the splats that had covered what differs return, the
            topmost first;
  --pits    and four times the near ground is scanned, as far as a visitor's camera comes: from straight above and from sixteen sides, without
            perspective, in tiles of 5 mm a pixel (tiles()). No sample of visitors' places comes close to
            every square metre: the trails round El Meteorito were full of dark pits, 2 to 5 cm wide, where the checks from 256 places said 0.02%.
            With the scans, at the same number of splats: 0.10% of the near ground differs by more
            than 12 grey levels instead of 2.6%, and from the 256 places 0.02% instead of 0.24%. Two scans were not enough (1.7%). near/far/pits.py
            measures it from sides of its own.
            Beyond the circle visitors stand in the scan gets coarser: 8 mm a pixel from 8 m on, 13 mm from 16 m on (RINGS_), still finer than a
            screen shows them from there.
            --pits-at: other places as well. El Meteorito's ravine begins 14 m from the middle and ends at 60: beyond the scan its shaded walls lost
            half their splats, and the painted ground showed through in streaks (v11, never published).
  --refit   and at last those that stay take over what the others drew: colour, opacity and size are fitted until the thinned scene looks like the
            whole one (near_refit.py). At Pirca del Chango Amaro, where 5 million had to become 2: 0.7% of a
            visitor's picture off by more than 12 levels instead of 9.6%. The whole one is drawn fine and averaged, as a camera sees it, and the
            thinned one as the app does, faded: landmarks.json without `plainBlur` (--plain: with it).
  --headset so much of all these looks is taken at eye level, from anywhere in the circle, looking all round and level, as someone with a headset
  does; on the page the camera always looks inward. Tried with .3 on 28 Dec 2026 for the file that
            phones and headsets share, and not used: at Pirca del Rubio Mugre 1.5% of the page's pictures were off by more than 25 levels instead of
            1.3%, a headset's 2.4% instead of 2.3%; at Pirca 1 of Caleta Ardiles .42% instead of .35%, and
            1.2% instead of 1.4%. A million splats is what limits it, not where it looks from.
  --check   so many views that had no part in the choice: whole and thinned are drawn from there, and compared in blocks of 8 pixels. READ THIS LINE.
            --pic: the worst places, whole on the left, thinned on the right.
Until the morning of 2026-12-27 the weights were summed over the 96 views of a round. The low reefs off El Meteorito show only from 14 m up and
higher, in three views of a hundred: in a round without one of those they weighed nothing, and all of them went at once. The report, made from the
same views, said that nothing was missing. Before that: by pixels alone (a rock 80 m off kept its large plain discs and lost the small ones that draw
its cracks); by rings of distance
(rocks at 80 to 110 m lost 15% and a ravine's walls nothing); by size and distance from the middle, near_graft.py --total (the ground beyond 31 m went
down to a sixth). --always: these stay whatever they carry.
```

## tools/near_refit.py

```text
near_refit.py <scene> <whole.splat> <thinned.splat> <out.splat> [--rounds 5] [--parts 3] [--reach 17] [--looks 140] [--tiles 200] [--land v6] [--check
96] After near_keep.py: the splats that stay take over what those that went had drawn. A white shell that lay half under four clear red splats shines
by itself once they are gone (the red trail at Pirca del Chango Amaro turned white), and where a dark one went from between two stones there is a
hole. So the whole scene is drawn from many places (the near ground in a scanner's tiles from seventeen sides, near_keep.py's tiles(); everything from
where the app lets a visitor's camera be, its stands()), the thinned one from the same, and what differs is shared out among the splats that show
there: a little of it to each one's colour, its opacity and its size. As many splats as before, where they were, turned as they were. Each sample has
another colour behind it all, so that no splat learns to be a little transparent instead of a little darker.
The colours themselves are fitted to the whole scene's own colour in each pixel, whatever is behind (since the morning of 28 Dec 2026). Before, they
followed that random colour behind wherever the thinned scene let a little more through than the whole: each place kept the hue of the last ones
drawn. A grey rock on the shore of Pirca 1 of Caleta Ardiles got purple edges; 0 to 24 squares of 2 m in each scene made before were off by 3 to 6
levels. `--rounds 2` on a finished file takes most of it away. The app draws in one of two ways. Plain: every splat is widened by .3 pixel^2. That's
what the trainers do, at the photos' own size. But from farther away than the photos the smallest splats come out many times too large, and what lies
on top drowns the rest: from 45 m the red trail was white, the ground 7 levels too bright, at an eighth of the photos' size 13. Faded (--fade, the
default; landmarks.json without `plainBlur`): widened, and fainter by as much. near_fit.py's splats have the photos' .3 pixel^2 in their own size, so
they lose nothing near by. At the photos' size both are as good (16.5 grey levels off the photos), at a quarter of it 11.4 against 16.0, at an eighth
10.1 against 20.2 (27 Dec 2026, Pirca del Chango Amaro). An older model (msplat's or Brush's own) is better plain near by. What the fit aims at is the
whole scene drawn up to four times as fine and averaged, as a camera sees it; so the thinned one makes up for what fading takes. The steps are those
of a least-squares fit in which every pixel's error is shared among those that draw it by how much they can do about it (the sums can't overshoot,
whatever lies over whatever). --check: views and tiles that had no part in it, before and after.
Until 30 Dec 2026 a splat covered at most 240 pixels of a picture, so one right before the camera came out as a square: in 9 of 48 visitors' views at
Pirca del Rubio Mugre more than a hundredth of the picture was off. near_student.py's teacher is drawn with this too.
```

## tools/near_student.py

```text
near_student.py <scene> <teacher.splat> <few.splat> <out.splat> --land <version> [--views 640] [--steps 8000] [--still 90] [--lose .35] [--most
1000000] [--plain] [--check 128] [--pic out.jpg] The phones' file, after near_keep.py: its million splats learn from pictures of the finished
computer's file to look like it. near_refit.py fits their colour, opacity and size; here they may move, turn and change their shape as well, and those
that hardly show are put to use where most is missing. A pirca whose visitors can walk 26 m from its middle (El aguilucho, 30 Dec 2026) had 249,000
splats within 15 m on phones, half as many as before its far ground was made of splats: from 3 m away its walls were specks on a blur. No photo takes
part: the teacher is the finished scene, with every repair, from where the app lets a visitor's camera be (near_keep.stands), every other view twice
as large. So nothing new can come in, and nothing that was put right gets lost. Nothing may be taken from where it is needed (30 Dec 2026, the first
files it made: behind El aguilucho's hill and in fields 35 to 90 m from Pirca 2 of Caleta Ardiles the ground had dissolved into blobs. They show in
few of 448 random views, only a third of those was asked each time what hardly shows, and what hardly showed went, down to the last splat; the test
views, as random as the others, said that all was well). So the views are chosen now: half of them as visitors stand, the others so that between them
all of them show every place at its best twice, out of 1,400 visitors' views, 200 of a headset's and the near ground piece by piece from above and
from eight sides. All of them are asked. No spot of 2 m ever loses more than --lose of its splats (until the afternoon of 30 Dec 2026 a place of 4 to
8 m, and spots inside were emptied: near/far/giveback.py looks for such spots afterwards). Beyond the near ground a splat goes only if it shows far
less than its own neighbours do (measured by all splats, a field 57 m off, made of a few large discs, got a hole of 4 m), and what shows in none of
the views stays. At the end the ground is looked at from above and from four sides out to --still metres: what is worse than before is named.
The trainer is msplat, as in near_fit.py (tools/ext/msplat, its arrays open to Python: near_param). It draws every splat widened by .3 pixel^2; the
app makes it fainter by as much as well (faded). So before each step each splat gets the opacity the app would draw it with in that view, and
afterwards what the step has changed is given back to its own. --plain: the app draws this scene plain.
Each step has another colour behind everything, so that nothing learns to be a little transparent instead of a little darker. No needles: at most
--round times longer than wide. Run it through tools/capped.sh, alone on the graphics chip.
```

## near/far/giveback.py

```text
giveback.py <scene> <teacher.splat> <before.splat> <learned.splat> <out.splat> --cap 2000000 [--reach 90] [--pic f.jpg] [--dry]
After the learning (tools/near_student.py): where the ground came out worse than it went in, the splats from before the learning come back. The
learning puts splats that hardly show to use elsewhere, and its limit on what a place may lose counted squares of 4 to 8 m: a spot of two or three
metres inside one of them could lose nearly all it had. (It counts spots of 2 m since the same afternoon; this finds what is left, in Pirca 2's phone
file 235 spots instead of 303.) Pirca 2 of Caleta Ardiles, 30 Dec 2026: 81 splats became 7, 57 m from the middle, and the painted ground showed in a
hole two metres wide, on the computer's file and on the phones' one; the log had named the place ("LOOK, worse than before"). Whole scene, before and
after are drawn from straight above, five centimetres a pixel, and compared in squares of 25 cm. A spot counts where it is off by more than --off grey
levels now and by --worse more than before, from --least m2 on; with --ring metres round it, it gets its old splats and gives up the new ones. For the
limit (--cap) as many others go, every place's own smallest, the same share of each (least.py); nothing beyond --reach is touched. Nothing new comes
in: before and after are both the same scene. Half a minute, 5 GB.
```

## tools/least.py

```text
least.py   which splats go when a file has to come down to a limit after something was put into it: every place gives up the same small share, its own
           smallest first. For giveback.py and whoever else needs room. Until 31 Dec 2026 the smallest of the whole scene went, by their size as a
           visitor sees them. The small rocks in the bay at Pirca 1 of Caleta Ardiles are made of cubes a few centimetres wide, 50 to 70 m off, so
           they were the smallest of all: when a phones' file needed room for 19,000 splats, eight rocks vanished, and no number said so (they are a
           hundredth of a percent of a picture). A ranking for the whole scene always empties the same places first.
As a script: least.py --test
```

## near/far/lone_back.py

```text
lone_back.py <scene> <before.splat> <file.splat> <out.splat> [--cap 1000000] [--lone shore/<scene>/lone_light.splat]   the small rocks in the sea
(shore_lone.py) as they were before the learning They are shells of small cubes, 40 to 80 m off, a few pixels each in few views: the learning thins
them and leaves small holes, through which one sees the water behind (Pirca del Rubio Mugre: 6 of 35 rocks with holes before, 20 after). Nothing about
them has to be learned. So whatever lies within 12 cm of one of their splats goes, and what lay there before comes back; rocks that weren't in the
file before don't come. For the limit every other place gives up the same share of its smallest (least.py). near/far/lonefull.py measures them. A few
seconds, 2 GB.
```

## near/far/phones.sh

```text
phones.sh <scene> <trial name, e.g. p1>   only the phones' and headsets' file of a live scene, made anew: its million splats learn (near_student.py)
from pictures of the live computer's file to look like it. The computer's file, the land and the sky stay; nothing new comes in, and every repair is
in the teacher. For scenes whose computer's file has more than two million splats: learned down to two million it is rougher from 2 to 4 m off (Pirca
del Rubio Mugre, 30 Dec 2026), so it stays as it is. About 20 minutes; every heavy step waits for its turn. The files: env2/app/<site>_land_<trial>*;
what to LOOK at: shore/<scene>/phones/*.jpg and checks/near/<scene>_<trial>/. Publishing: cp -c the four _light files to the next free version, then
gsplatLightUrl and gsplatHeadsetUrl in landmarks.json; "lightPlainBlur": false as well where the scene has plainBlur, because new files are made to be
drawn faded. (The teacher is drawn faded there, too: drawn plain it is pale from high up, and at Pircas de Amaro the new file learned both, right from
close by and pale from far, and got neither.)
```

## tools/splat_merge.py

```text
splat_merge.py   splats taken out of a scene are taken over by the nearest that stay (used by near_keep.py for what lies farther off)
Rock 80 m away is one layer of splats, each a pixel or two wide for a visitor. Take half of them away and the sea shines through. So each one that
goes is added to its nearest neighbour that stays, of much the same colour and lying the same way: that one gets the middle, the spread and the mean
colour of the two (their first two moments, by how much each covers), so it's a little larger and nothing opens. Only for what is a pixel or so wide:
near by it would blur.
```

## tools/sky_crumbs.py

```text
sky_crumbs.py <scene> <in.splat> <out.splat> --land v11 [--from 20] [--pic out.jpg] [--dry]   what hangs in the sky from where visitors stand
Bits of a bush or of a rim, 20 to 60 cm over the ground, belong to it by any measure in space (shore_join.py joins what is within half a metre), but
on a skyline they are dark specks in the air. So this looks as a visitor does, from places all over their circle, eye height and higher, all round:
what the splats draw there that touches neither the ground, nor the sea, nor anything that does, with sky on all sides, is taken out. Then once more,
for what hung on by that. Nearer than --from metres from the middle nothing is touched: there it's twigs of a bush right before the camera. LOOK at
the picture: the places with most of it, before and after.
```

## tools/light_crumbs.py

```text
light_crumbs.py <scene> <full.splat> <light.splat> <out.splat> --land v4 [--pic out.jpg] [--dry]   what only the phone's and headset's file has, and
the computer's hasn't The phone's version is trained by itself, from fewer and larger discs, and joined and cleaned by itself. So it can keep things
the full version got rid of: at Pircas de Amaro a soft grey ball and a few specks hung over the surf, three metres up, plain to see on a phone and in
a headset, and every check looked at the computer's file (sky_crumbs.py finds only what stands before the sky). Splats with nothing of the full
version near them are gathered into clumps, and each clump is looked at from six places of a visitor's, close up, in three pictures: the full version,
the light one, and the light one without it. A clump goes if the light picture is nearer to the full one without it; if a hole opens, or a rock is
only drawn a little beside its place, it stays. **Where the full version shows nothing, it goes only if it hangs free** (less than --held of what is
right round it lies at its own distance): the phone's wall of El Meteorito's pit has fewer gaps than the computer's, and the first trial tore it open
to be like the other. LOOK at the picture: full, light, light without.
```

## near/far/closegaps.py

```text
closegaps.py <scene> <in.splat> <out.splat> [--also <in> <out>[@most splats]] [--in "e,n;e,n;..." ...] [--reach 20] [--pic out.jpg] [--dry]     small
gaps in the ground of a finished scene, closed with ground from right beside them What no photo looks into (behind a dead shrub, under a rock's edge)
stays without splats. Farther out the painted ground shows there and nobody notices; within some 18 m that ground lies deep under a slope, painted
nearly black (near_middle.py: right in a pit and between a wall's stones), so the page shows a black hole in open ground (Majada Tia Elsa, 30 Dec
2026). tools/open_face/find.py names such places. Seen from straight above: open spots of --least m2 or more whose rim is even ground, within --reach
metres of the middle; the finished splats beside them are copied in, a hand's breadth at a time (quilt() in shore_tops.py), moved, not turned, onto a
surface stretched from rim to rim. An uneven rim (a pit, a crack, what lies between two walls) is left open and named, and so are the scene's real
hollows (near.hollows in scenes.json, --not "e,n,r;...": a well's mouth), what is larger than --most, and water on the painted ground (--land
<version>). --in closes a place all the same, and closes nothing else. Every file gets the same pieces from the same places, each from its own splats;
with "@1000000" as many of its least visible splats go out as it takes. INVENTED ground: say so. LOOK at the picture: before | after, from straight
above (magenta: open), the closed spots outlined.
```

## near/far/likewhole.py

```text
likewhole.py <scene> <whole.splat> <land> <file.splat> ... [--n 48] [--pic out.jpg]   how far each file is from the whole one: from where the page's
visitors stand (near_keep.stands), from where a headset stands (headset.py's places), and from close by (things 1 to 5 m off) Blocks of 8 pixels: grey
levels between their colours, the share over 12 (to be seen) and over 25 (a gap); and counted by contrast, as near_keep.py does, so that the shade
counts too. The whole one is drawn up to four times as fine, faded, and averaged: that is what it looks like from close by, at any distance. The
others are drawn as the app draws them. Each file is drawn as the app draws that very file, faded or plain (visitor.fades): the live files of Pircas
de Amaro, Meteorito and Pirca 3 of Caleta Ardiles are plain, new ones are faded. --pic: for each file its worst places in the page's views, whole and
file. About a minute, 4 to 8 GB. Less is nearer to the whole, not nicer: LOOK from close by as well (NEAR=1 both.sh).
```

## near/far/headset.py

```text
headset.py <scene> <whole> <thinned>[,…] <land> [n]: how far a thinned file is off the whole one from where a headset stands: eye level, anywhere in
the visitors' circle, looking all round and level. The worst places, whole and thinned: shore/<scene>/headset_<name>.jpg
```

## near/far/pagelook.py

```text
pagelook.py <scene> <whole> <thinned>[,…] <land> [n]: headset.py's counterpart: how far a thinned file is off the whole one from where the page lets a
camera be (near_keep.py's own check, but for a file that is finished, and without the headset's looks). The worst places:
shore/<scene>/page_<name>.jpg
```

## near/far/sizes.py

```text
sizes.py <site> <land version> <out.jpg> <reference>[+],<other>[+][l],... "<e,n,u>e,n,u" ...   how much a smaller file loses: the same visitor's views
with each splat version (trial app on 3060; + draws the whole file, l takes the phone's), against the first: how far the pictures are from it (PSNR;
and the share of pixels that are more than 24 of 255 off), and how sharp they are (variance of the Laplacian, the first = 100%)
```

## near/far/pits.py

```text
pits.py <scene> <whole.splat> <thinned.splat>[,another] [--reach 17] [--pic out.jpg] [--px .004]
What thinning took from the near ground, looked at like with a scanner: whole and thinned drawn from straight above and from eight sides, 35 degrees
up, without perspective, in tiles at --px metres a pixel, the whole one twice as fine, faded, and averaged, the thinned ones as the app draws them,
each file faded or plain as it is there (visitor.fades; near_keep.py's own scan has other sides). By distance from the middle: how much of the area
differs by more than 12 and 25 grey levels, over blocks of 3 cm. The picture: the worst tiles' worst places (60 cm wide), whole, then each thinned
one.
```

## near/far/thin_light.sh

```text
thin_light.sh <scene> <site> <version>   the phone's and headset's file of a finished shore scene thinned again from shore/<scene>/_s_light.splat, as
shore_rocks.py's step `thin` does it, without touching the computer's file. Waits its turn; 15 to 20 minutes
```

## near/far/thin_rest.sh

```text
thin_rest.sh <scene> <site> <version>   what follows the thinning of the phone's file, as shore_rocks.py does it, by hand and beside the queue: small
rocks whole again, surf off them, crumbs in the sky, near the middle, and those only the phone's file has. Two or three minutes, 3 GB
```

## tools/first_entry.py

```text
first_entry.py <site> [--app ~/repos/splatacama-cliff] [--name "..."] [--description "..."] [--dry]
A new place's entry in an app that shows finished scenes (the local one, or the copy it will be published from), made from its entry in the trial app
(TRIAL, else ~/repos/splatacama-surroundings), once tools/surround_all.sh has been through. The surroundings' files and sky take the place of the
first model's; what only the trial needs goes. From then on tools/near_app.py, near_ground.py, far_ground.py and near/far/upfiles.sh treat the place
like any other. The files are cloned into the app's public/local-assets/; the preview, the pin's picture and the photos' places get names with a
version and lie in env2/app as well, for upload_r2.py: upfiles.sh doesn't take them. Nothing is uploaded. Left to do by hand: a name and a description
in Spanish, and the place in src/data/places.json (a test wants every scene in exactly one place).
```

## tools/name_version.py

```text
name_version.py <site> <trial, e.g. s5> <final, e.g. v11> [--dry]
Gives a trial version its final name: every file env2/app/<site>_land_<trial>* is cloned (no space taken, and a later trial run that writes the old
file leaves the clone alone) to a name with <final> in it. Refuses if any such file is there already: a live file never changes, because visitors'
browsers keep it for a year. Copies called ..._before... stay behind. The version's .json names its own pictures afterwards, not those of the trial or
the older version they were made from (near_middle.py and near_rim.py read them there; until 30 Dec 2026 deleting a scene's trial files would have
broken its next repair). The app's own files (.psplat) are left out: pack them afterwards (shore_rocks.py or near_ground.py, --from pack).
```

## near/far/entry.py

```text
entry.py <trial app's landmarks.json> <landmarks.json to publish> <site>=<version> ... [--dry]
Puts scenes that were shown under a trial name (pirca2-10_land_s3) into the landmarks.json that will be published, under their final name (=v3): what
the trial's entry says, with the names changed and nothing else. Refuses when the two entries differ in anything but the scene's own files, the
numbers that say how its land file is read (photos, rows, rise), how far out its picture from above is a satellite's (aboveFar), the switch
`plainBlur` and the order. Before it: tools/name_version.py and near/pack3.sh; after it: near/far/upfiles.sh with J=<that landmarks.json>.
```

## near/far/upfiles.sh

```text
upfiles.sh <version name, e.g. meteorito_land_v11> ...   uploads (DRY=1: only says what it would do; J=another landmarks.json) every file of that name
that landmarks.json in the app's folder names, and nothing else
```

## tools/upload_r2.py

```text
Upload a site's files to the app's R2 bucket (the last step before the landmarks.json entry, README.md step 6).

Each file goes to the bucket's root under its own name, which is the name landmarks.json gives. A file the bucket
already has with the same content is skipped. A file the bucket has with different content is refused unless
--replace is given: the live site may be loading it right now, and replacing it changes the live site before the
code that goes with the new file is deployed. Give a changed file a new name instead (e.g. <id>_center_v2.splat)
and switch landmarks.json in the same commit.

The key lives outside the repo in a file outside every repository (R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID,
R2_SECRET_ACCESS_KEY; an R2 token with Object Read & Write on this bucket only). Another file can be given with
the R2_ENV environment variable. Nothing here prints the key.

Usage (from ~/datasets/pircas-work; uv fetches boto3 from the header above):
  uv run tools/upload_r2.py --site <scene id> [--dry-run] [--replace]     # build_scene.py's outputs
  uv run tools/upload_r2.py <file>... [--dry-run] [--replace]             # anything else (previews, thumbnails)
```

## tools/app_local_assets.py

```text
The offline version of the app: gathers a copy of every file the app loads from the bucket (each name in the app's
src/data/landmarks.json, places.json and sounds.json, the map's in src/map/region.ts, and what all moving seas share in src/effects/movingSea.ts) from
this machine's disks into <app dir>/public/local-assets/, with no downloads. Build the app with NEXT_PUBLIC_LOCAL_ASSETS=1 and it loads them from
there (README, "Offline version").

A name can exist on disk in several versions: the copy whose size equals the bucket's is taken
(checks/local_assets_sizes.json, the bucket's sizes when last checked; --check-bucket asks again, headers only),
else the only copy, else the newest, which is reported. Copies are APFS clones (no extra disk space).

Usage: app_local_assets.py <app dir> [--check-bucket]
```

## near/far/build80.sh

```text
build80.sh   the local app (~/repos/splatacama-cliff, served on port 3080) built beside the queue: about 20 s and 6 GB; starts only with half of the
             memory free and stops when less than 30 % is left. Restart the server afterwards. DIR=<another folder>; ONLINE=1: with the files from the
             bucket, as Vercel builds it
```
