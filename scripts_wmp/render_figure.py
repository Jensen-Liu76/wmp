"""Figure: what the nondeterministic renders look like, and where the varying pixels are.
usage: python render_figure.py GL_FRAMES.npz ENV_RUN1.npz [ENV_RUN2.npz ...] OUT.png"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

gl = np.load(sys.argv[1])['frames'].astype(int)
env = np.concatenate([np.load(f)['frames'].astype(int) for f in sys.argv[2:-1]])
out_path = sys.argv[-1]
font = ImageFont.load_default()


def varying(frames):
    return (frames.max(0) != frames.min(0)).any(-1)


def up(img, k):
    return Image.fromarray(img.astype(np.uint8)).resize((img.shape[1]*k, img.shape[0]*k), Image.NEAREST)


def mark(im, mask, k, color=(255, 0, 0), r=None):
    d = ImageDraw.Draw(im)
    r = r or 2*k
    for y, x in zip(*np.nonzero(mask)):
        cx, cy = x*k+k//2, y*k+k//2
        d.ellipse([cx-r, cy-r, cx+r, cy+r], outline=color, width=2)
    return im


def zoom_panel(frames, mask, k=22, half=5):
    """Crop around the first varying pixel in two renders that differ; label pixel values."""
    ys, xs = np.nonzero(mask)
    y0, x0 = ys[0], xs[0]
    a = frames[0]
    b = next(f for f in frames[1:] if (f[y0, x0] != a[y0, x0]).any())
    tiles = []
    for f, lab in ((a, 'render A'), (b, 'render B')):
        crop = f[max(y0-half, 0):y0+half+1, max(x0-half, 0):x0+half+1]
        im = up(crop, k)
        d = ImageDraw.Draw(im)
        cy, cx = y0-max(y0-half, 0), x0-max(x0-half, 0)
        d.rectangle([cx*k, cy*k, cx*k+k-1, cy*k+k-1], outline=(255, 0, 0), width=2)
        v = f[y0, x0]
        d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
        d.text((3, 2), f'{lab}: pixel ({y0},{x0}) RGB = {tuple(int(c) for c in v)}', fill=(255, 255, 255), font=font)
        tiles.append(im)
    w = sum(t.width for t in tiles)+8
    canvas = Image.new('RGB', (w, tiles[0].height), (255, 255, 255))
    canvas.paste(tiles[0], (0, 0)); canvas.paste(tiles[1], (tiles[0].width+8, 0))
    return canvas


def titled(im, text, width=None):
    width = width or im.width
    c = Image.new('RGB', (max(width, im.width), im.height+20), (255, 255, 255))
    ImageDraw.Draw(c).text((4, 4), text, fill=(0, 0, 0), font=font)
    c.paste(im, (0, 20))
    return c


mg, me = varying(gl), varying(env)
p1 = titled(mark(up(gl[0], 4), mg, 4), f'(a) raw OpenGL test: 4x MSAA + lighting + translucent quad blended twice. Red = pixels that change between renders ({int(mg.sum())})')
p2 = titled(zoom_panel(gl, mg), '(b) zoom: the same pixel in two renders differs by 1 in one channel (invisible to the eye)')
p3 = titled(mark(up(env[0], 3), me, 3), f'(c) our scene 100035, both cameras (MuJoCo, 4x MSAA). Red = pixels that change over 24 renders ({int(me.sum())}), all on the translucent green goal pad')
p4 = titled(zoom_panel(env, me), '(d) zoom on a varying pad pixel in our scene')
W = max(p.width for p in (p1, p2, p3, p4))
H = sum(p.height for p in (p1, p2, p3, p4))+30
fig = Image.new('RGB', (W, H), (255, 255, 255))
y = 0
for p in (p1, p2, p3, p4):
    fig.paste(p, (0, y)); y += p.height+10
fig.save(out_path)
print('saved', out_path, fig.size)
