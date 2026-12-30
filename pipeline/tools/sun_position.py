"""Where the sun stood when a site was photographed, for the app's landmarks.json ("sun": the shadows of the site's
people and of the plants around it): its compass bearing and its elevation, in degrees, from the photos' time and GPS.

The photos' EXIF holds local time without its zone, so give the zone: Chile's coast is at UTC-4 from early April to
early September and UTC-3 otherwise. How hard the shadows were ("shadows": 1 under a clear sky, toward 0 under cloud)
is for the person to judge from the photos; the app's default is 1.

Usage: sun_position.py <photo or folder> [...] --utc-offset -4
"""
import argparse
import glob
import math
import os
from datetime import datetime, timedelta, timezone

from PIL import ExifTags, Image

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+")
ap.add_argument("--utc-offset", type=float, required=True, help="hours: the photos' local time minus UTC")
args = ap.parse_args()


def sun(when, lat, lng):
    """NOAA's solar position: compass bearing and elevation in degrees, at a UTC time"""
    day = (when - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400
    mean_longitude = math.radians((280.460 + 0.9856474 * day) % 360)
    anomaly = math.radians((357.528 + 0.9856003 * day) % 360)
    ecliptic = mean_longitude + math.radians(1.915) * math.sin(anomaly) + math.radians(0.020) * math.sin(2 * anomaly)
    tilt = math.radians(23.439 - 0.0000004 * day)
    right_ascension = math.atan2(math.cos(tilt) * math.sin(ecliptic), math.cos(ecliptic))
    declination = math.asin(math.sin(tilt) * math.sin(ecliptic))
    sidereal = math.radians((280.46061837 + 360.98564736629 * day + lng) % 360)
    hour = sidereal - right_ascension
    lat = math.radians(lat)
    elevation = math.asin(math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(hour))
    bearing = math.atan2(-math.sin(hour), math.tan(declination) * math.cos(lat) - math.sin(lat) * math.cos(hour))
    return math.degrees(bearing) % 360, math.degrees(elevation)


files = []
for path in args.photos:
    path = os.path.expanduser(path)
    files += sorted(glob.glob(os.path.join(path, "*.[Jj][Pp]*[Gg]"))) if os.path.isdir(path) else [path]
taken = []
for path in files:
    exif = Image.open(path).getexif()
    stamp = exif.get_ifd(ExifTags.IFD.Exif).get(36867)
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    if not stamp or 2 not in gps:
        continue
    degrees = lambda v, ref: (float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600) * (-1 if ref in "SW" else 1)
    when = datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc) - timedelta(hours=args.utc_offset)
    taken.append((when, degrees(gps[2], gps[1]), degrees(gps[4], gps[3])))
if not taken:
    raise SystemExit("no photo with a time and GPS position")
taken.sort()
when, lat, lng = taken[len(taken) // 2]
first, last = sun(*taken[0]), sun(*taken[-1])
bearing, elevation = sun(when, lat, lng)
local = when + timedelta(hours=args.utc_offset)
print(f"{len(taken)} photos, {taken[0][0] + timedelta(hours=args.utc_offset):%Y-%m-%d %H:%M} to "
      f"{taken[-1][0] + timedelta(hours=args.utc_offset):%H:%M} local; the sun went from bearing {first[0]:.0f}, "
      f"elevation {first[1]:.0f} to {last[0]:.0f}, {last[1]:.0f}")
print(f'landmarks.json (the middle photo, {local:%H:%M}): "sun": {{ "bearing": {bearing:.0f}, "elevation": {elevation:.0f} }}')
