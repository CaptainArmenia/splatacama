"""tiles.py <video folder> <out folder>   the three pictures every moving sea shares, for the viewer (src/effects/movingSea.ts): real foam, wind ripples, smooth noise

- sea_foam_v1.webp: the foam of foam_tile.py, 24 m of it. Green: its height field, over 6 and up by half. Red: that number's square, over 9. Averaged over a pixel, the two say how much the height varies inside it, so
  the foam covers as much of the water from afar as from near. Blue: the foam's own light and shade. The height is in green because a picture with loss keeps green in full, red and blue at half the sharpness.
- sea_ripples_v1.webp: the slopes, across and along the wind, of waves that run mostly one way: 3 to 60 of them to the tile, the long ones the highest.
- sea_noise_v1.bin: four fields of noise with nothing smaller than a sixteenth of the tile, each with a spread of 1 (over 6, up by half). 256 x 256 x 4 plain bytes, the first row at the bottom, and no picture: a picture would
  have to carry the fourth as its transparency, and Safari's engine changes the colours of a picture where it is transparent (by up to 173 of 255 here).

With loss the first two are a quarter of their size (0.47 MB for 1.9). It moves the edges of the finest threads of foam by a few centimetres; how much of the water the foam covers changes by one part in a hundred at the most, which is printed.
The noise and the ripples come from fixed seeds: every run gives the same files.
"""
import io, os, sys
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SEED, FOAM_QUALITY, RIPPLE_QUALITY = 7, 95, 95


def to_bytes(a): return (np.clip(a, 0, 1) * 255).round().astype(np.uint8)


def foam(video):
    height = np.load(f"{video}/tex/L.npy"); light = cv2.imread(f"{video}/tex/tile.png").astype(np.float32).mean(-1); light = light - gaussian_filter(light, 14, mode="wrap")
    return np.stack([to_bytes(height * height / 9), to_bytes(height / 6 + .5), to_bytes(light / light.std() / 6 + .5)], -1)


def noise(rng, size=256):
    k = np.fft.fftfreq(size) * size; k = np.hypot(*np.meshgrid(k, k)); fields = []
    for _ in range(4):
        f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * np.exp(-((k - 6) / 4.) ** 2)).real; fields.append(to_bytes(f / f.std() / 6 + .5))
    return np.stack(fields, -1)


def ripples(rng, size=512):
    k = np.fft.fftfreq(size) * size; across, along = np.meshgrid(k, k); k = np.hypot(across, along) + 1e-6; way = np.arctan2(across, along)
    strength = np.where((k >= 3) & (k < 60), k ** -3.2, 0) * np.maximum(np.cos(way), 0) ** 3; waves = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) * np.sqrt(strength)
    a, b = (np.fft.ifft2(1j * q * waves).real for q in (across, along)); spread = np.sqrt((a ** 2 + b ** 2).mean() / 2); a, b = (to_bytes(q / spread / 7 + .5) for q in (a, b)); return np.stack([a, b, np.full_like(a, 128)], -1)


def packed(a, quality):
    out = io.BytesIO(); Image.fromarray(a).save(out, "WEBP", quality=quality, method=6, use_sharp_yuv=True); return out.getvalue()


def cover(tile, share, halvings):          # what the viewer's shader makes of the foam at a share of cover, seen that many halvings smaller (seaLace there)
    t = tile / 255.
    for _ in range(halvings): t = .25 * (t[::2, ::2] + t[1::2, ::2] + t[::2, 1::2] + t[1::2, 1::2])
    high = t[..., 1] * 6 - 3; spread = np.maximum(t[..., 0] * 9 - high * high, 0); return 1 / (1 + np.exp(-1.702 * (high - 4.91 * ((1 - share) ** .14 - share ** .14)) / np.sqrt(.45 ** 2 + spread)))


def main():
    video, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(SEED); f, n, r = foam(video), noise(rng), ripples(rng)
    for name, data in (("sea_foam_v1.webp", packed(f, FOAM_QUALITY)), ("sea_ripples_v1.webp", packed(r, RIPPLE_QUALITY)), ("sea_noise_v1.bin", n[::-1].tobytes())): open(f"{out}/{name}", "wb").write(data); print(f"{name}: {len(data) / 1000:.0f} KB")
    back = np.asarray(Image.open(f"{out}/sea_foam_v1.webp").convert("RGB"))
    for h in (0, 2, 4): print(f"foam seen {2 ** h} times smaller, its cover where 15, 40, 70 and 95 % are asked for:", "  ".join(f"{100 * cover(f, s, h).mean():.1f} (with loss {100 * cover(back, s, h).mean():.1f})" for s in (.15, .40, .70, .95)))


if __name__ == "__main__": main()
