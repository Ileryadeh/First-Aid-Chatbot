"""Assistant avatar from logo.png: artwork scaled to fill a white circle (for 32px chat avatars).

Usage:  python scripts/make_avatar.py assets/logo.png assets/avatar.png
"""
import sys
import numpy as np
from PIL import Image, ImageDraw

src, dst = sys.argv[1], sys.argv[2]
SIZE, SS, FILL = 256, 4, 0.94   # farthest ink pixel sits at 94% of the circle radius

logo = Image.open(src).convert("RGBA")
a = np.asarray(logo).astype(int)
ink = (a[..., 3] > 250) & (a[..., :3].min(axis=2) < 235)      # opaque and coloured: not the white tile or its edge
ys, xs = np.where(ink)
art = logo.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)).convert("RGB").convert("RGBA")  # drop tile alpha
ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

# Farthest ink pixel from the art's centre decides the scale.
iy, ix = np.where(ink)
cy, cx = (ink.shape[0] - 1) / 2, (ink.shape[1] - 1) / 2
reach = np.sqrt((iy - cy) ** 2 + (ix - cx) ** 2).max()
S = SIZE * SS
scale = (S / 2 * FILL) / reach
art = art.resize((round(art.width * scale), round(art.height * scale)), Image.LANCZOS)

canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(canvas).ellipse((0, 0, S - 1, S - 1), fill=(255, 255, 255, 255))
canvas.alpha_composite(art, ((S - art.width) // 2, (S - art.height) // 2))
circle = Image.new("L", (S, S), 0)
ImageDraw.Draw(circle).ellipse((0, 0, S - 1, S - 1), fill=255)
canvas.putalpha(Image.fromarray(np.minimum(np.asarray(canvas.getchannel("A")), np.asarray(circle))))
canvas.resize((SIZE, SIZE), Image.LANCZOS).save(dst, optimize=True)
print(dst, f"art fills {art.width / S:.0%} x {art.height / S:.0%} of the avatar")
