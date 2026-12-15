"""Report Figure 2: two renders of the same state (det_check.py outputs), goal-pad crop, differing pixels.
usage: python scripts_wmp/msaa_pad_figure.py results/render_det/det1.npz results/render_det/det2.npz OUT.png"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

A, B = (np.load(f)["frame"] for f in sys.argv[1:3])
m = (A.astype(int) != B.astype(int)).any(-1)
za, zb = (np.load(f)["z_live"] for f in sys.argv[1:3])
print("differing pixels", int(m.sum()), "of", m.size, "| latent shift", np.linalg.norm(za-zb)/np.linalg.norm(za))
font = ImageFont.load_default()
y0, y1, x0, x1, k, K = 52, 72, 200, 222, 3, 17   # crop in the 128x256 two-camera frame (right camera)
ctx = Image.fromarray(A[:, 128:]).resize((384, 384), Image.NEAREST)
ImageDraw.Draw(ctx).rectangle([(x0-128)*k, y0*k, (x1-128)*k, y1*k], outline=(255, 40, 40), width=3)


def crop(F):
    im = Image.fromarray(F[y0:y1, x0:x1]).resize(((x1-x0)*K, (y1-y0)*K), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for y, x in np.argwhere(m):
        d.rectangle([(x-x0)*K, (y-y0)*K, (x-x0+1)*K-1, (y-y0+1)*K-1], outline=(255, 40, 40), width=3)
    return im


diff = np.full((y1-y0, x1-x0, 3), 235, np.uint8)
for y, x in np.argwhere(m):
    diff[y-y0, x-x0] = (220, 30, 30)
panels = [(ctx, "(a) right camera, render A"), (crop(A), "(b) render A, goal-pad crop"), (crop(B), "(c) render B, same state"),
          (Image.fromarray(diff).resize(((x1-x0)*K, (y1-y0)*K), Image.NEAREST), f"(d) pixels that differ: {int(m.sum())} of {m.size:,}")]
H, gap, top = max(p.height for p, _ in panels), 24, 34
out = Image.new("RGB", (sum(p.width for p, _ in panels)+gap*3, H+top), "white")
x = 0
for p, lab in panels:
    out.paste(p, (x, top+(H-p.height)//2)); ImageDraw.Draw(out).text((x, 4), lab, fill=(0, 0, 0), font=font); x += p.width+gap
out.save(sys.argv[3])
