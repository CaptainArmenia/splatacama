"""tool_docs.py <docs folder, e.g. ~/repos/splatacama-publish/docs/reconstruction/tools> [--check]
The reference part of the documentation in the app's repository: every tool of the pipeline in its own words (its docstring, or the comment at a shell script's top), grouped by step, one page a group. Run it again whenever a
tool changed; it writes only what differs. --check writes nothing: it says what would change, which tools are in no group, and what looks private.
The repository is public: home folders are written as ~, and anything that looks like a mail address, a key or a private name stops it."""
import ast, pathlib, re, sys, textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent; T = ROOT / "tools"; F = ROOT / "near" / "far"
GROUPS = [
    ("photos-and-cameras", "Photos and camera positions", "Chapter 2. `new_scene.py` runs the usual ones in order, and those of the first model.", [
        "new_scene.py", "capture_layout.py", "capture_light.py", "sun_position.py", "strip_photo_dates.py", "sfm.sh", "sfm_aliked.sh", "sfm_aliked_near.sh", "sfm_pick.py", "sfm_compare.py", "pose_check.py", "drop_cameras.py", "camera_layout.py",
        "intrinsics_check.py", "photo_gains.py", "analyze_scene.py", "new_site_frame.py", "new_capture_frame.py", "level_from_cameras.py", "site_cameras.py", "far/sheet.py", "far/aims.py", "far/add_scene.py", "far/set.py"]),
    ("first-model", "The first model", "Chapter 3.", ["msplat_photo_subset.sh", "new_capture_trial.sh", "ply_to_splat.py", "splat_no_sky_sea.py", "shoreline.py", "photo_support.py", "splat_actual.py", "splat_skirt.py", "sky_gradient.py", "app_new_site.py", "site_masks.py", "eval_views.py", "eval_sheet.py", "compare_sheet.py", "topdown_ply.py"]),
    ("land-and-sky", "The land out to the horizon, and the sky", "Chapter 4. `surround_all.sh` runs them in order.", [
        "surround_all.sh", "surround_prep.py", "surround_tilt.py", "surround_level.py", "surround_skyline.py", "scene_level.py", "surround_stereo.py", "surround_second.py", "surround_points.py", "surround_dem.py", "surround_shore.py", "surround_coast.py", "surround_open.py",
        "sky_land.py", "sea_land.py", "sea_strips.py", "trench.py", "surround_heights.py", "surround_tone.py", "surround_model.py", "surround_surface.py", "surround_stacks.py", "surround_flat.py", "surround_ridge.py", "surround_layout.py", "surround_photos.py",
        "surround_paint.py", "surround_sat.py", "surround_twigs.py", "surround_finish.py", "patchfill.py", "surround_sky.py", "surround_top.py", "surround_ortho.py", "surround_tracks.py", "surround_above.py", "surround_grain.py", "surround_mesh.py",
        "surround_horizon.py", "surround_clean.py", "surround_export.py", "surround_judge.py", "surround_air.py", "splat_light.py", "surround_app.py", "surround_views.py", "surround_shots.py", "surround_check.py", "surround_low.py", "surround_worst.py",
        "surround_oldnew.py", "surround_fewer.py", "surround_slim.py", "surround_walk.py", "surround_walkpaint.py", "far/ground_again.sh", "far/far_depths.sh"]),
    ("land-special", "Land that needs more than the usual steps", "A cliff one photo shows, hills only low photos show, ground nobody saw from above. Chapter 8.", [
        "mono_depth.py", "surround_headland.py", "surround_headland.sh", "surround_made.py", "surround_paintin.py", "surround_far.py", "surround_far.sh", "surround_far_depth.sh", "surround_pose.py", "surround_plan.py", "surround_plan_tiles.py", "surround_plan_try.py", "plan_quilt.py",
        "far/high_depth.sh", "far/two_photos.py", "mono_piece.sh", "one_depth.py", "one_splats.py", "far/ledges.py", "land_drop.py", "land_photo.py", "land_twin.py", "land_walls.py", "land_hollows.py", "land_sharp.py", "land_tone.py", "satellite_cut.py", "land_satellite.py", "land_dress.py", "far/landview.py", "sky_scraps.py", "far/skyline.py", "land_patch.py", "land_teeth.py", "plain_grain.py", "ground_glare.py", "bare_ground.py"]),
    ("near-ground", "The near ground", "Chapter 5. `near_ground.py` runs them in order.", [
        "near_ground.py", "near_stereo.sh", "near_sky.py", "near_seeds.py", "near_fill.py", "near_plants.py", "near_close.py", "near_mix.py", "near_thin.py", "near_join_points.py", "mono_photos.sh", "near_mono.py", "near_unseen.py", "near_wash.py", "near_tone.py", "near_oddhue.py",
        "near_tiles.py", "near_pick.py", "near_eyes.py", "near_people.py", "near_people_far.py", "near_nobody.py", "near_behind.py", "near_stamp.py", "near_ghost.py", "near_left.py", "near_old.py", "near_fit.py", "near_rim.py", "near_graft.py", "near_better.py",
        "near_bled.py", "near_unused.py", "thin_things.py", "spare_zone.py", "near_comb.py", "near_sink.py", "near_under.py", "near_middle.py", "near_mend.py", "near_plug.py", "near_dark.py", "near_bright.py", "near_crumbs.py", "photo_bits.py",
        "near_app.py", "near_view.py", "near_plan.py", "near_seedplan.py", "near_blind.py", "near_held.py", "near_score.py", "stage_compare.py"]),
    ("two-flights", "Two flights over neighbouring places", "Chapter 5, \"Two flights\".", ["two_flights_fit.py", "two_flights.py", "two_flights_level.py", "two_flights_splats.py"]),
    ("hills-cliffs-shore", "Hills, cliffs, far rocks, the shore and the sea", "Chapter 6. `far_ground.py` runs them in order.", [
        "far_ground.py", "painted_hills.py", "shore_lib.py", "shore_mask.py", "shore_wet.py", "shore_people.py", "shore_beside.py", "shore_points.py", "shore_known.py", "shore_whole.py", "shore_stand.py", "shore_pick.py", "shore_press.py", "shore_close.py", "shore_tops.py", "shore_slopes.py",
        "shore_preview.py", "shore_places.py", "shore_views.py", "shore_crest.py", "shore_lone.py", "shore_carve.py", "shore_water.py", "sea_hue.py", "shore_foam.py", "sea_people.py", "shore_join.py", "stamp_lib.py", "shore_hidden.py", "shore_stamp.py", "shore_spare.py", "shore_strings.py",
        "far/standing.py", "far/lost.py", "far/lone_mix.py", "far/lone_swap.py", "far/lonefoam.py", "far/lonelook.py", "far/lumps.py", "far/ownhue.py", "far/pale.py", "far/unpuff.py", "far/unface.py", "far/cutbox.py", "far/out_of.py", "far/hanging.py", "far/veil.py", "far/take.py", "far/facade.py", "far/topview.py", "far/cropcmp.py", "far/hut_02.sh", "far/back.py",
        "far/shore1.sh", "far/rest.sh", "far/batch.sh", "far/previews.sh"]),
    ("finished-files", "Thinning, phones and headsets, the app's files, publishing", "Chapters 7 and 10.", [
        "near_keep.py", "near_refit.py", "near_student.py", "far/giveback.py", "least.py", "far/lone_back.py", "far/phones.sh", "splat_merge.py", "sky_crumbs.py", "light_crumbs.py", "far/closegaps.py", "far/likewhole.py", "far/headset.py", "far/pagelook.py", "far/sizes.py", "far/pits.py", "far/thin_light.sh", "far/thin_rest.sh", "first_entry.py", "name_version.py", "far/entry.py", "far/upfiles.sh", "upload_r2.py",
        "app_local_assets.py", "far/build80.sh"]),
    ("checks", "Looking at a scene, and finding out what is wrong", "Chapters 8 and 9.", [
        "scene_check.py", "visitor.py", "look.py", "lookp.sh", "look_round.sh", "visit_round.py", "visit.sh", "round_view.py", "detect_dir.py", "vr_shots.py", "far/both.sh", "far/up_close.py", "far/emptied.py", "far/lonefull.py", "far/reach.py", "far/reachable.py", "far/from_inside.py", "far/highviews.py", "far/round.py", "far/over.py", "far/outward.py", "far/people.sh", "far/differ.py",
        "far/cpu.py", "far/hit.py", "far/seen.py", "far/spot.py", "far/pv.py", "far/who.py", "far/whosplat.py", "far/kinds.py", "far/what.py", "far/steps.py", "far/roll.py", "far/tex.py", "far/pic.py", "far/patch.py", "far/plan.py", "far/heights.py", "far/votes.py", "far/deep.py",
        "far/exact.py", "far/feet.py", "far/follow.py", "far/crop.py", "far/duo.py"]),
    ("panoramas", "360° photos", "", ["pano_meta.py", "pano_sfm.py", "pano_register.py", "pano_site.py", "pano_depth.py", "pano_depth_fit.py", "pano_shots.py"]),
    ("running", "Running things without running out of memory", "Chapter 1.", ["uvp.sh", "capped.sh", "far/wait.sh", "far/light.sh", "far/hold.sh", "far/after.sh", "far/tonight.sh", "tool_docs.py", "export_scripts.py"]),
]
FOLDERS = [("open_face", "A hill's or rock's shaded side that visitors look through"), ("cliff_photos", "A cliff the scene's own photos cut off, from other pictures of the place"), ("pano_hills", "Hills behind a place, from its 360° photo"), ("far_coast", "A far coast of its own, in layers"), ("moving_sea", "The photographed sea, moving")]
WORDFILE = pathlib.Path("~/.config/splatacama/private_words.txt").expanduser(); WORDS = [w for w in (WORDFILE.read_text().split("\n") if WORDFILE.exists() else []) if w.strip()]          # names and words that must not get into a public page
PRIVATE = re.compile("|".join([r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"/Users/\w+", r"\b(?=[A-Za-z]*\d)(?=\w*[A-Z])(?=\w*[a-z])[A-Za-z0-9]{28,}\b", r"(?<!R2_)sec" + r"ret(?!_ACCESS_KEY)", "pass" + "word", *WORDS]), re.I)


def words(p):          # what a tool says about itself
    t = p.read_text()
    if p.suffix == ".py": return ast.get_docstring(ast.parse(t)) or ""
    L = [];
    for x in t.split("\n")[1 if t.startswith("#!") else 0:]:
        if not x.startswith("#"): break
        L.append(x[2:] if x.startswith("# ") else x[1:])
    return "\n".join(L).strip()


def public(t):          # no home folder, and nobody quoted
    t = re.sub(r"/Users/\w+", "~", t).replace("$HOME", "~"); t = re.sub(r"\b([Tt])he(\s+)user's\b", r"\1he\2owner's", t); t = re.sub(r"\b([Tt])he(\s+)user\b", r"\1he\2owner", t)
    t = re.sub(r"~/\.config/\S+", "a file outside every repository", t); return re.sub(r"([Tt]he owner[^\"\n]{0,90}?):?\s\"[^\"]{12,}\"", r"\1", t)


def tidy(t):          # the same, in lines one can read. Not for a folder's README.md: a row of a table has to stay on one line
    t = public(t); L = []
    P = []          # lines that were only broken because they were long are one paragraph again
    for x in t.split("\n"):
        go_on = P and len(P[-1][1]) > 150 and x and not re.match(r"\s|[-*|(]|usage|\w+\.(py|sh)\b", x, re.I) and not re.match(r"\s{2,}\S+\s{2,}", P[-1][1])
        if go_on: P[-1] = (P[-1][0] + " " + x, x)
        else: P.append((x, x))
    for x, _ in P:
        key = re.match(r"\s*[\w./-]+(?: <[^>]*>)?\s{2,}(?=\S)", x) or re.match(r"\s*(?:- |\* )?", x); L += textwrap.wrap(x, 150, subsequent_indent=" " * min(len(key.group(0)), 40), break_long_words=False, break_on_hyphens=False) or [""]
    return "\n".join(L)


def main():
    out = pathlib.Path(sys.argv[1]).expanduser(); dry = "--check" in sys.argv; pages = {}; listed = set(); bad = []; index = []
    for key, title, about, names in GROUPS:
        body = [f"# {title}", "", (about + " " if about else "") + "Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.", ""]
        for n in names:
            p = F / n[4:] if n.startswith("far/") else T / n; listed.add(p)
            if not p.exists(): print(f"no such tool: {n}"); continue
            show = f"near/far/{n[4:]}" if n.startswith("far/") else f"tools/{n}"; d = tidy(words(p)) or "(says nothing about itself)"; body += [f"## {show}", "", "```text", d.replace("```", "'''"), "```", ""]; bad += [(show, m.group(0)) for m in PRIVATE.finditer(d)]
        pages[f"{key}.md"] = "\n".join(body).rstrip() + "\n"; index.append(f"| [{key}.md]({key}.md) | {title} | {len(names)} |")
    for d, title in FOLDERS:
        t = public((T / d / "README.md").read_text()); t = re.sub(r"^# .*\n", "", t, count=1); pages[f"{d}.md"] = f"# {title}: `tools/{d}/`\n\nThe folder's own notes: the order of its steps, and what went wrong on the way.\n" + ("\n" if not t.startswith("\n") else "") + t.rstrip() + "\n"
        bad += [(d, m.group(0)) for m in PRIVATE.finditer(t)]; index.append(f"| [{d}.md]({d}.md) | {title} | {len(list((T / d).glob('*.py')))} |")
    rest = sorted(p.name for p in list(T.glob("*.py")) + list(T.glob("*.sh")) if p not in listed and p.name != "shore_rocks.py"); helpers = sorted(p.name for p in list(F.glob("*.py")) + list(F.glob("*.sh")) if p not in listed)
    pages["README.md"] = "\n".join(["# The pipeline's tools", "", "Every tool in its own words: what it does, how, and why it was needed. These pages are generated from the tools themselves (`tools/tool_docs.py` in the pipeline folder); don't edit them by hand. The chapters say when to use which.", "",
                                     "| Page | What | Tools |", "|---|---|---|", *index, "", "Search these pages for a word that describes what you see (\"crumbs\", \"streaks\", \"halo\", \"foam\"): the descriptions name the flaw each tool was written against.", "", "## Not described here", "",
                                     "Older approaches that nothing uses any more, the app's map, its sounds, the plants of the oldest scenes, and small one-off scripts: " + ", ".join(f"`{x}`" for x in rest) + ".", "", "Further helpers in `near/far/`: " + ", ".join(f"`{x}`" for x in helpers) + "."]) + "\n"
    if bad: print("looks private:", bad[:20]); sys.exit(1)
    for n, t in pages.items():
        p = out / n; same = p.exists() and p.read_text() == t
        if not same: print(f"{'would write' if dry else 'wrote'} {n}: {len(t) / 1000:.0f} KB")
        if not same and not dry: out.mkdir(parents=True, exist_ok=True); p.write_text(t)
    print(f"{len(listed)} tools described, {len(rest)} older ones and {len(helpers)} helpers only named")


if __name__ == "__main__": main()
