# 11. Lessons: what was worse, and how the checks fooled us

## Tried, and not to be repeated without a new idea

**Surroundings**

| Tried | What happened |
|---|---|
| A terrain mesh from elevation data with satellite colours round a cropped splat | A visible second layer, wrong colours, "synthetic". Even lined up to a metre, a leaning scene doubles the horizon |
| A 360° photo as a backdrop behind the splat | Looks wrong as soon as one moves |
| Letting the scene fade into haze (a "bubble") | Accepted for three days, replaced by the real surroundings |
| Generated views to train from new angles | Walls and boulders that don't exist |
| Cleaning renders with an image model and training on them | No new ground, and water on pale sand |
| Painting far ground into the training views, six rounds | Each round fixed one flaw and made another |
| An image model for ground seen from above | It ignores scale and draws a generic desert |
| Cutting the scene where photos stop backing it | Holes in every tent; shards on the skyline |
| Limiting the camera so that bad sides don't show | Rejected |
| Measuring all far depths a second time, starting from the finished scene | The same share of right depths. It had looked like a gain after a rough first pass on 16 photos |
| A photo of tufts laid on the painted land as a picture | Right from the photo's place; from above, combed strokes three to six times too long |
| A drawn sea: waves on a surface, foam from a texture | It looked drawn. The sea of the photos can move, by what was measured on real waves ([chapter 15](15-moving-sea.md)) |

**Near ground and rocks**

| Tried | What happened |
|---|---|
| Longer training, more weight on structure, more splats | Nothing: a needle is a problem of shape, not of number |
| Opaque discs behind surfaces, to stop see-through | A fringe round every beam |
| Finding heights by how well the photos agree | Right to a centimetre where many look, useless where few do |
| A photo laid flat as a texture on the ground | No sharper than the splats: the photos are the limit |
| One contrast for each colour channel when evening out photos | A blue road |
| Learning from the near photos only | The sides facing away fell apart |
| Splats at the measured depth of a single photo over moving water | Right from the photo's place, blue lace from anywhere else |
| Lifting surf rocks to the scene's sea level | They floated |
| Training ground that only one low side photographs | Right from that side; from above, pale, coloured and black blotches. It is held now, then dressed with measured pieces (chapter 6) |

**Thinning**

| Tried | What it opened |
|---|---|
| By size, or by distance from the middle | The ground from 31 to 50 m |
| By pixels covered | A headland made of small discs |
| By rings of distance | The rocks at 80 to 110 m |
| Merging everywhere | A blurred near ground |
| Protecting a circle | The same pits, just outside it |
| Choosing by faded pictures | Twice the error |

**Positions and first models:** DISK features lost photos on the difficult sites. Brush's models wash out grey in 8 bits. Masking people in the first training, capping the splats and dropping direction-dependent colour were each worse than the trainer's defaults.

## How the checks fooled us

- **"Better everywhere", said the comparison with the photos.** It used the same photos the training had used. The sides those photos didn't show had fallen apart.
- **"99.5 % is left", said the thinning.** It asked the views it had chosen by. Reefs that show in three views of a hundred were gone.
- **Every number passed, and the trail was full of pits.** 256 viewpoints don't come close to every square metre.
- **Solidity was better than ever, and the tent was in rags.** The number counts ground.
- **The page matched the photos at 99 %, and the horizon was broken.** No photo showed the horizon in question.
- **A page picture looked right, and the measurements were from another version.** Read the version in the log.
- **A view looked terrible, and no visitor could ever take it.** Check that first.
- **A "gap no photo sees" was in six photos, sharp.** The matching had failed, not the photographer.
- **"Not measured" was taken for "can't be measured".** The plain behind a pirca on a hill came out as smooth paint with bowls in it, and for a day everything was done to hide that: bowls filled, streaks stamped over, the paint made grainy. Then one look at which photos had been compared with which: those that showed the plain had been matched with photos from lower down that look at the hill. With partners that see the same ground the plain is there. When something stays unmeasured that photos show sharply, ask first what they were matched with.
- **"Two photos agree", said the measurement.** They stood side by side, close to the ground, and made the same mistake: 60,000 points of a floor 5 to 20 m under the real one. Agreement counts when it comes from different sides, or from a second method.
- **"Level with the ground round it", said the levelling.** The only heights it knew lay on two hills, so it filled the real slope between them, two metres too high, with a wall round it. From above that looked tidy. It came out when the filled places were held against points measured later. A repair needs evidence it didn't use: hide half of what was measured, repair with the rest, and see whether the hidden half comes closer.
- **"Fixed", within the radius that was looked at.** Seven false dips had been mended by hand, all within 45 m, because the list stopped there. Eight more lay at 50 to 120 m, two of them 20 m across, in full view from above. A list has to say how far it looked.
- **The sea was cyan, and every check passed.** Its far parts had no photo of their own and got the mean of a hundred, taken at two different hours. No check held the new sea's colour against the photos or the live scene.
- **The moving sea was as bright as the photos at every distance, and its breakers were wrong:** too long, too thin, and too few near the beach. An average hides what the eye sees first. Counting the white pieces, how long and how thick, showed it.
- **The waves moved, and the foam in the corner didn't.** It was painted into the land's picture, with the water of the moment the photo was taken. Whatever begins to move shows up everything round it that stays still. Before setting a part of a picture in motion, list what else in it would have to move.
- **The sea below the hill passed every check and hardly moved.** They asked whether anything jumps, flickers or has the wrong colour. None asked whether one sees it move at all. A check answers what it was asked; what it is all for needs one of its own.
- **The headland across the bay was a dune, and every check had passed.** One of them counts splats and stops at 450 m. Another asks whether there is land where the photos have land, and a dune is land. The eye goes by the outline: a jagged edge with surf at its foot is a coast, a soft one isn't.
- **"Take the nearest", said the fallback.** Far rock faces with no measured rock beside them all took their colours from the same three points, however far away: flat beige slabs on the far hills. A "nearest" needs a distance beyond which it doesn't count.
- **The black tufts were the photo's own frame.** Straightening a photo leaves a black edge a few pixels wide. Whatever reads single pixels must know where the photo really ends.
- **One gain for each photo wasn't enough.** A photo's corners are darker than its middle, and ground seen from low down lies in the corners. Whole photos agreed, and the plain still had wedges with sharp edges, clearest in a map of its broad colours with the contrast stretched. Look at such a map whenever ground is put together from single photos.
- **Two pale blue patches stood on the skyline.** They were sea. Photos with very little sea in them had no sea mask at all, so the strip between two rocks was measured where the rocks are. A rule with a threshold needs an answer for what lies below it.
- **"As blue as the sea", said the first repair, and took every crest for water.** It had been tried on one scene with grey light. In the blue haze of two others, rocks and houses are just as blue. Comparing each pixel with what lies right above and right below it holds in any light. Try a rule on the scene that looks least like the first one.
- **A white patch between two rocks was a piece of sky.** A few pixels of sky in the gap had been taken for land, and the training put a sheet in the sky's colour there. At eye height it melts into the sky; from above it is a white patch on the ground. Colour alone can't find such patches, since pale stones and lichen look the same. The photos can: no stone hangs where several of them look through to open sky (`sky_scraps.py`). The same test, whatever the colour, finds the tufts that were stood up on the flat top of a rock because it had passed for plain.
- **An olive patch hung in the pirca's own wall.** Between two stones lay a large splat of which the photos, taken from above, saw a few pixels. Any colour with the right brightness satisfied the training. A visitor's eye is lower than the drone and looks straight in. Whatever the photos barely see has a brightness, but no colour you can trust (`near_oddhue.py`).
- **"Softer than the live one", said my eye, 2.5 m from a wall that no photo shows from nearer than 9 m.** Measured in the photos' own detail, the new one was as good there and better everywhere else. The live one's crispness was grain. Before mending sharpness, ask the photos whose detail is real.
- **"Twenty photos show it", said the list of painted places.** They had it in their frame. In nineteen of them the pirca's own wall stood in front. In sight means nothing nearer on the same line, and the scene itself knows what is nearer.
- **The plain beyond the splats looked washed out, and nobody asked by how much.** Measured, the painted land was 8 % brighter than the splats beside it, in every direction. A difference that is the same everywhere is a tone, not a flaw of single places: measure it before repairing patches.
- **A limit holds only at the size it counts.** No place may lose more than a third of its splats, said the learning, and a place was 4 to 8 m wide. A spot of two metres went from 81 splats to 7, and the limit had been kept. (It counts spots of 2 m now, and what is lost all the same comes back afterwards.) It was found by comparing the ground before and after in squares of 25 cm, a size at which a hole can't hide in an average.
- **"No splats here", said the tool, and laid ground.** It had been written for hollows that no photo shows. Beyond the last splats there are none either, but there the painted land shows the photos' own bushes, and 5,000 m² of them went under bare gravel. Every check asks whether there are splats and how sharp they are, so covering something good made the numbers better. It was found with the live scene beside the new one at eye height, in every direction.
- **"0.2 % of the blocks are off", said the check of the finished file, and a ridge was full of holes.** The check counts pixels, and a ridge 185 m off is ten pixels high. The eye goes there first, because behind it is the sky. What stands against the sky needs a check of its own, on the finished file and not only on the whole one.
- **Two million were too few for a plain of tufts.** The budget had been the same for every scene without walls. Making a plain of real splats turns it into thousands of small edges, and after thinning they went soft. The first round of the refit already says so, long before the last check. It took a third such scene until the tool was made to notice by itself and take more: a number that has to be corrected by hand twice belongs in the tool. (And the better answer came a day later: not more splats, but letting the two million learn.)
- **The remedy was tried where the illness was, and then given to everybody.** Seen from 18 m up, the satellite's ground made a horizon of streaks right. As a default step it also reached scenes where nobody gets higher than 8 m, and there it wiped out bushes the photos show. The test pictures had been taken from a height no visitor reaches. Before a repair becomes a default, ask where its flaw can be seen at all, and let the tool ask that too.
- **The red field was red.** A rule that evens out coloured patches had been right at the place it was made for, where the patches were single photos' light. At the next one it bleached a field of succulents. Colour that several photos agree on belongs to the ground.
- **The holes were black because black had once been right.** The land painted under the splats is dark wherever it lies deep, so that a gap in a pit's wall looks like shade. On an open slope the same rule turned every small gap into a black hole. What stands in for missing things has to suit the place, and a gap in plain ground is best closed with ground.
- **The new walls had no tops, and the car stood in a hole.** Each repair was right by itself, and each cleared a little round its own place first: the roof took the walls' upper edge, the car took the road. When several repairs touch, their order is part of the repair. Do first what clears most, and run them all again from the untouched file, by script.
- **"Woven walls", said the page, and the processor's drawing showed them whole.** The page fades what is smaller than its dots, the drawing didn't. Judge a file in the page, and in the mode the page will use for it.
- **A crown without a palm.** Nothing measured was wrong, and nothing that hung there was wrong either: what was missing was the shed under it, which a mask had called water. When something floats, first ask what should be holding it up.
- **"Better than before", and before was yesterday.** The new scene was held against the near ground made the day before, not against what visitors had. So nobody saw that the published scene's tin roof, gate and tarpaulin were cleaner than the new ones, until the two were laid side by side by eye. Every comparison should end with the version that is live.
- **The roof was full of gravel.** Burnt white in every photo, it couldn't be measured, so it passed for a hollow that no photo shows, and was closed with the ground from beside it. The picture of what was closed had shown it in pink all along. A hollow isn't two metres up.
- **47 photos had measured the gap in the gate.** They all agreed, and all were wrong in the same way: where a rail stands before a pale road, the match takes the rail's distance for both. Three photos looked through. Counting votes can't settle such a case, and neither can the photos' own picture, since from there the cloth has the right colour. What settled it was a person's knowledge of what a gate is, an outline and a colour.
- **One stray point made a square "measured".** The plain kept gaps where nothing was drawn, because each held a point or two. Ask how much of an area is covered, not whether anything is there.
- **One strip of the plain came out white.** Its photo had been evened out against the pale half of the measured ground beside it, because dark tufts disturbed the comparison. A comparison needs the same kind of thing on both sides, or it corrects a difference that isn't there.
- **Every check had passed, and a headland was missing.** One check asked for the sky alone, one for what is painted, one for rocks with water all round, and the page pictures were looked at in half size. Each knew its own fault. The simplest question came last: hold the scene against every photo a visitor could have taken, at full size, and ask what the photo has against the sea and the sky that the scene hasn't.
- **The ridge was 196 m off, and "the best three photos" said 117.** Photos that can't even see a thing match it somewhere by chance. Add up how strongly each one agrees and let those taken close by count most; a mean of the best few throws the only two witnesses in with the noise.
- **One photo counted as five.** A loop ran over five points and got one, so "two photos contradict it" was in truth one, and half of a crest was thrown out in loose blocks. The same mistake wrote past its memory and crashed one run in three. A tool that crashes now and then has miscounted before.
- **The bay was rock.** The masks of eight photos called a strip of glittering water land. At the first scene the new repair was tried on, that had been a few corners; at the next one it was ten square degrees, and the repair would have built a wall out of it. What settled it was the scene's own painted sea: along the same line of sight, water has nearly its colour, and rock is darker or redder.
- **The new crest was pale, and the colour match had made it so.** To give a photo's piece the scene's colours, a straight line was laid through thousands of pairs: the photo's colour here, the splat's there. Each far splat is a little soft and a little beside its place, and such noise always makes the line too flat. With a slope of 0.6, dark bushes and bright sand came out nearly alike. Compare means over squares, spread against spread, and never let the line be flatter than the photo is lighter or darker as a whole.
- **The stones in the shade went first, and nothing said so.** The thinning weighed each splat by grey levels, and the check counted in the same levels. In a shaded wall all stones are within 20 levels of each other, so by that count none of them mattered, and the dark behind them showed as blotches. An eye sees contrast: 5 levels are nothing in the sun and a lot in the shade. When a check uses the tool's own measure, it shares the tool's blind spot.
- **"All is well", said the test views, and two fields had dissolved.** Splats that hardly showed were being put to use elsewhere. The views to learn from and the views to test with had been drawn by the same rule, so what the first ones hardly showed, the second ones hardly asked about. It came out in a picture from straight above, where no visitor ever is. Test from places the tool has never used, chosen by another rule. And whatever takes things away needs a limit for each place: in one ranking for the whole scene, a field 60 m off always comes last.
- **"Nearly the same", said the average over 48 views, and from 3 m the gravel had bristles.** The views were spread as visitors are, and visitors are mostly 8 to 40 m from what they look at. The new file had saved its splats exactly where those views look least: right in front of the visitor. What is close needs numbers of its own, and pictures at full size.
- **Both sides of the comparison were drawn by the same tool, and the tool was wrong.** It cut every splat off at 240 pixels, so one right before the camera came out as a square. Teacher, pupil and check all had the same squares in the same places, so no number could notice. In about ten of 48 views more than a hundredth of the picture was wrong, in the worst one two fifths. It came out when the worst places were looked at in full size. Now and then lay a drawing of your own tool beside the page itself.
- **"Worse for a headset", said the check, and it had been given the wrong original.** It compared both files with the pool from which the old one had been chosen, so the old one could only win. Against the scene as it should look the new one was better by half. Before you believe a comparison, ask what it calls the truth, and who was made from it.
- **Every number had got better, and eight rocks were gone from the bay.** To make room for 19,000 splats, the smallest of the scene had been thrown out. Small rocks far off are made of the smallest, so nearly all of them went from the same few places. A ranking for the whole scene always empties the same places first; let every place give up the same share. The rocks fill a hundredth of a percent of a picture, so only two things find such a loss: the pictures side by side at full size, and a list of the places that lost most of what covered them.
- **The pupil was asked for two brightnesses of the same ground.** An older file is drawn plain by the app, so its pictures were made that way for the lesson, too: right from close by, pale from high up. The new file learned a mean of both. Show the pupil what the ground looks like, not what an old way of drawing makes of it.
- **The pale dashes under the far crests weren't in the scene.** They came from the app's own edge smoothing, which mixes sky into the last pixel of the land behind. No repair of the scene would have changed them. When a flaw is one pixel wide at any distance, switch the app's drawing steps off one by one before touching the data.
- **A better score came from a quarter of the photos.** The memory guard had stopped the depth run at photo 24 of 102, and nothing said so.
- **A step missing from the ledger was missed.** The hills step stood there as "for scenes by the sea". The next inland scene was shown with cones of paint for hills.

## What made the largest differences, in order

1. Measuring every surface in the photos and starting the training from those points.
2. Land and sky from the site's own photos instead of elevation data and satellite pictures.
3. Splats for the hills, cliffs and rocks out to 450 m.
4. Visitors' views in the training that forbid seeing through measured surfaces.
5. Choosing what stays by what visitors would notice, scanning for pits, and letting it learn to look like the whole.
6. Evening out the photos' brightness against each other.
7. Putting the base right first: the sky and sea masks, and the false dips of the painted land. Every later step builds on them, and its mistakes are then dressed up as rock.
8. Looking from where visitors stand, all round, at three heights.

## Ways of working that paid off

- **Try on one scene, then write the tool, then run it on all.** Every tool here began as a repair of one place.
- **A preview before every long step.** Seconds of drawing plain discs save a quarter of an hour of training.
- **Several scenes in one queue**, each stopping where someone has to look.
- **Ask what the photos show** before inventing, before deleting, before correcting.
- **Use what one knows about a thing.** A wall is flat, a gate is mostly air, water is level. One such fact settles in seconds what no amount of comparing photos could.
- **Mend the cause, not the place.** Three repairs of the same kind on one scene mean that a step before them is wrong. Find it, put it right in the tool, and the next scene doesn't have it.
- **Judge each file by itself.** The files for computers and for phones are separate. When one gained and the other lost, publish the one that gained.
- **When a repair is approved, protect it.** The next pass once replaced a cliff the owner had called amazing with one that scored better.
- **Keep each version until the next is accepted**, and all settings in one file with a note on why.
