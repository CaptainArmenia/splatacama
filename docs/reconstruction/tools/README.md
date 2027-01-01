# The pipeline's tools

Every tool in its own words: what it does, how, and why it was needed. These pages are generated from the tools themselves (`tools/tool_docs.py` in the pipeline folder); don't edit them by hand. The chapters say when to use which.

| Page | What | Tools |
|---|---|---|
| [photos-and-cameras.md](photos-and-cameras.md) | Photos and camera positions | 24 |
| [first-model.md](first-model.md) | The first model | 15 |
| [land-and-sky.md](land-and-sky.md) | The land out to the horizon, and the sky | 57 |
| [land-special.md](land-special.md) | Land that needs more than the usual steps | 37 |
| [near-ground.md](near-ground.md) | The near ground | 53 |
| [two-flights.md](two-flights.md) | Two flights over neighbouring places | 4 |
| [hills-cliffs-shore.md](hills-cliffs-shore.md) | Hills, cliffs, far rocks, the shore and the sea | 57 |
| [finished-files.md](finished-files.md) | Thinning, phones and headsets, the app's files, publishing | 25 |
| [checks.md](checks.md) | Looking at a scene, and finding out what is wrong | 46 |
| [panoramas.md](panoramas.md) | 360° photos | 7 |
| [running.md](running.md) | Running things without running out of memory | 9 |
| [open_face.md](open_face.md) | A hill's or rock's shaded side that visitors look through | 14 |
| [cliff_photos.md](cliff_photos.md) | A cliff the scene's own photos cut off, from other pictures of the place | 30 |
| [pano_hills.md](pano_hills.md) | Hills behind a place, from its 360° photo | 36 |
| [far_coast.md](far_coast.md) | A far coast of its own, in layers | 27 |
| [moving_sea.md](moving_sea.md) | The photographed sea, moving | 44 |

Search these pages for a word that describes what you see ("crumbs", "streaks", "halo", "foam"): the descriptions name the flaw each tool was written against.

## Not described here

Older approaches that nothing uses any more, the app's map, its sounds, the plants of the oldest scenes, and small one-off scripts: `actual_view_args.py`, `app_actual.py`, `app_full_splat.py`, `app_scene_site.py`, `app_sea.py`, `app_shots.py`, `apply_registration.py`, `bubble_publish.py`, `build_scene.py`, `build_train_set.py`, `c3_scene_entry.py`, `camera_shots.py`, `contact_sheet.py`, `crop_center.py`, `crop_fade_only.py`, `drone_ortho.py`, `env_build.py`, `export_poses.py`, `far.sh`, `far_fit.sh`, `far_look.sh`, `far_match.py`, `far_paint.sh`, `far_real.sh`, `far_seeds.py`, `floaters_check.py`, `ground_coverage.py`, `ground_gen.py`, `ground_synth.py`, `ground_tiles.py`, `ground_views.py`, `lowest_view.py`, `near_backing.py`, `near_dataset.py`, `near_level.py`, `near_lining.py`, `near_merge.py`, `near_train.sh`, `near_trim.py`, `nosky_compare.py`, `offline_map_image.py`, `pano_train_set.py`, `patch_raster.py`, `people_masks.py`, `photo_cmp.py`, `place_photos.py`, `plan_paint.sh`, `ply_dc_only.py`, `ply_for_brush_viewer.py`, `prepare_all.py`, `preview_candidates.py`, `quest_probe.py`, `quest_vr_sweep.py`, `region_cbers.py`, `region_detail.py`, `region_map.py`, `region_relief.py`, `region_sr.py`, `register_by_renders.py`, `register_to_splat.py`, `render_at_photos.py`, `render_views.py`, `scrub_atlas.py`, `scrub_pick.py`, `sea_maps.py`, `sea_textures.py`, `sfm_disk.py`, `sfm_disk.sh`, `site_entry.py`, `sound_check.py`, `sound_coast.py`, `sound_credits.py`, `sound_files.py`, `sound_loops.py`, `sound_scan.py`, `sound_sites.py`, `sound_species.py`, `splat_bubble.py`, `splat_cut_box.py`, `splat_ext_colours.py`, `splat_ground_cache.py`, `splat_plan.py`, `splat_reach.py`, `train_far.sh`, `train_queue.sh`, `visitor_probe.py`, `visitor_survey.py`.

Further helpers in `near/far/`: `along.py`, `asphoto.py`, `at.py`, `beside.py`, `close.py`, `coves_2-10.sh`, `edge.py`, `ground_batch.sh`, `level.py`, `light_all.sh`, `light_run.sh`, `lookrock.py`, `map.py`, `masks.py`, `near_fit_before_eyes.py`, `near_fit_before_shore.py`, `near_tone_before_shore.py`, `ours.py`, `pair.py`, `pair.sh`, `pairs.py`, `pick_views.py`, `prev.py`, `pts.py`, `rampmap.py`, `ray.py`, `relay.sh`, `rock_11.sh`, `rock_12.sh`, `run1.sh`, `shore_close_try.py`, `shore_points_try.py`, `switch.sh`, `then_02.sh`, `views.sh`, `village_02.sh`, `zoom.py`.
