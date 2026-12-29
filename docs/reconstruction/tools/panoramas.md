# 360° photos

Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/pano_meta.py

```text
Print the pose metadata of DJI 360 panoramas (EXIF GPS and the DJI / GPano XMP fields).

usage: uvp tools/pano_meta.py <pano.jpg>... [--json out.json]
```

## tools/pano_sfm.py

```text
A model to register a 360 panorama in (tools/pano_register.py), for a scene whose COLMAP database is gone: new SIFT
features on the scene's undistorted photos, matched photo to photo, and points triangulated from the poses the scene
already has (<scene dir>/dataset/sparse/0, East-North-Up). The poses are not touched, so the panorama lands in the
frame the scene's splat was trained in.

Usage: uvp tools/pano_sfm.py <scene dir> <out dir>      -> <out dir>/db.db, <out dir>/sparse_enu/
```

## tools/pano_register.py

```text
Register a drone 360 panorama (equirectangular) in a site's reconstruction.

The panorama is cut into pinhole views, which are registered in the site's COLMAP model like extra photos (SIFT
features, matched against every site photo, `colmap image_registrator`). All their 2D-3D matches then fit one pose for
the whole panorama: its position and its rotation in the site's East-North-Up frame.

usage: uvp tools/pano_register.py <pano.jpg> <sfm dir> <out dir> [--features sift|aliked]

<sfm dir> holds db.db and sparse_enu/ (the database is copied and the views added to the copy). Writes
<out dir>/matches.npz (each matched point's direction in the panorama's frame and its distance) and pose.json:
  center_enu          the panorama's position, metres, in the model's frame
  enu_from_pano       3x3 rotation, row-major. The panorama's frame is a three.js camera's looking at the image
                      centre: x to its right, y up, z away from it. A pixel (u, v) looks along
                      lon = (u / W - 0.5) * 360, lat = (0.5 - v / H) * 180,
                      (cos lat sin lon, sin lat, -cos lat cos lon)
  centre_azimuth      where the image centre looks, degrees from north toward east; tilt: how far the panorama's up
                      is from the model's up
  views, matches, rms_deg, ...   how well it fits
```

## tools/pano_site.py

```text
A registered 360 panorama (tools/pano_register.py) as the app shows it: web-sized images and the site's
landmarks.json `pano` entry, in the viewer's frame.

usage: uvp tools/pano_site.py <scene id> <pano.jpg> <pose.json> <out dir>

Writes <out dir>/<id>_pano360.jpg (8192 x 4096) and <id>_pano360_4k.jpg (4096 x 2048, for phones) and prints the
entry. The viewer's frame is ply_to_splat.py's (x east, y down, z north, turned by the scene's heading, the site's
centre at the origin) in viewer units (metres / metersPerUnit). `quaternion` (x, y, z, w) turns the panorama's frame
(a three.js camera looking at the image centre: x right, y up, z back) into it.
```

## tools/pano_depth.py

```text
Monocular depth for 360 panoramas with Depth Any Panoramas (DAP, Insta360 Research, CVPR 2026).

DAP is a panoramic depth foundation model (a DINOv3-Large encoder with a depth head and a sky head, trained on two
million indoor and outdoor panoramas). Its code is in tools/dap (github.com/Insta360-Research-Team/DAP, licence
CC BY-NC 4.0: non-commercial, with credit) and its weights in tools/dap/weights (Hugging Face
Insta360-Research/DAP-weights). Run with its environment, on the Mac's GPU:

  tools/dap/.venv/bin/python tools/pano_depth.py <out dir> <pano.jpg>... [--width 1024 2048]

Writes <out dir>/<pano name>_w<width>.npz for each width (the model was trained at 1024 x 512; wider inputs give
finer edges but less sure distances): `depth`, the model's distance along each pixel's ray in metres (its own scale:
tools/pano_depth_fit.py fits it to the site's reconstruction), and `sky`, its sky probability.
```

## tools/pano_depth_fit.py

```text
A panorama's monocular depth (tools/pano_depth.py) fitted to the site's reconstruction, and written for the app.

The model's distances are in its own idea of metres. The panorama's registration (tools/pano_register.py) left
thousands of reconstructed points with their true distance from the panorama and the pixel each is seen at, so the
depth map is checked against them and scaled to them: one factor, the median of true over predicted, or, with
--curve, a correction by distance too (the model is right to a few percent out to 10-20 m and then falls short more
and more toward its 100 m limit: a headland 270 m away comes out at 40 m). That puts the depth in the scene's metres, so the photo with depth
stands where the scene does.

usage: uvp tools/pano_depth_fit.py <scene id> <depth.npz> <reg dir> <pano.jpg> <out dir> [--curve] [--size 1024]

Writes <out dir>/<id>_pano360_depth.png (16 bits a pixel in the red and green bytes, high then low: the distance is
near * (far / near) ** (value / 65535) metres; 65535 is the sky), depth_check.jpg (the panorama, the depth map and
the fit) and depth.json (the `depth` entry for landmarks.json and the fit's numbers).
```

## tools/pano_shots.py

```text
Screenshots of a site's 360 photo against the reconstruction in the app, to check the registration by eye.

Usage: pano_shots.py <base url> <id> <out dir> ["dx:dy,..."]
Goes to the photo's viewpoint ("Foto 360°") and, at the first view and after each drag (pixels; default: a full
turn in quarter steps, then down), saves the photo, the scene and a 50:50 blend of the two (<n>_photo.jpg,
<n>_scene.jpg, <n>_blend.jpg), then a side-by-side sheet (sheet.jpg). In the blends a good registration shows one
sharp picture; a wrong one, a double image.
Against a local server the bucket's files get a CORS header (the bucket only allows production and localhost:3000).
LOCAL_FILES="<bucket file name>=<local path>,..." answers requests for files not uploaded yet.
MODES="photo,relief,scene": the views to shoot, by their button (relief is "Foto 3D", the photo with depth).
KEYS="KeyD:1200,KeyW:900": after the drags, hold each key that long (the relief and the scene move the camera with
W A S D Q E) and shoot again, a row per key: near things should shift against far ones, alike in both.
COLOURS=1: the relief in its colours by distance.
Run with playwright and pillow:
  uv run -q --no-project --python 3.12 --with playwright==1.63.0 --with pillow python tools/pano_shots.py ...
```
