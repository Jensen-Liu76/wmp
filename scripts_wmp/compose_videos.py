"""Side-by-side tau comparison videos + contact sheets from 256x256 eval videos.
usage: compose.py DIR  (expects DIR/raw/s<seed>_tau{0.4,1.0}.mp4)"""
import subprocess, sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

D = Path(sys.argv[1])
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
SMALL = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15)
S, UP = 256, 3


def read(p):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(p), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)


def panel(f, title, step, placed):
    im = Image.fromarray(f).resize((S*UP, S*UP), Image.NEAREST)
    out = Image.new('RGB', (S*UP, S*UP+40), 'white')
    out.paste(im, (0, 40))
    d = ImageDraw.Draw(out)
    d.text((10, 8), f'{title}   step {step}   placed {placed}', fill='black', font=FONT)
    d.text((8, 46), 'current views', fill='yellow', font=SMALL)
    d.text((8, 46+S*UP//2), 'active subgoal', fill='yellow', font=SMALL)
    return np.asarray(out)


def placed_at(stage_steps, step):
    return sum(s <= step for s in stage_steps)


STAGES = {  # from the re-run JSONs (identical to sweep 1)
    ('100684', '0.4'): [348, 714, 1180, 1701], ('100684', '1.0'): [],
    ('100060', '0.4'): [495, 1113, 1457], ('100060', '1.0'): [],
}
(D/'sheets').mkdir(exist_ok=True)
for seed in ('100684', '100060'):
    a, b = read(D/f'raw/s{seed}_tau0.4.mp4'), read(D/f'raw/s{seed}_tau1.0.mp4')
    n = min(len(a), len(b))
    h, w = S*UP+40, 2*S*UP+8
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                            '-r', '10', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                            str(D/f'compare_s{seed}.mp4')], stdin=subprocess.PIPE)
    for i in range(n):
        step = i*5
        fr = np.full((h, w, 3), 255, np.uint8)
        fr[:, :S*UP] = panel(a[i], 'tau 0.4', step, placed_at(STAGES[seed, '0.4'], step))
        fr[:, S*UP+8:] = panel(b[i], 'tau 1.0', step, placed_at(STAGES[seed, '1.0'], step))
        enc.stdin.write(fr.tobytes())
    enc.stdin.close(); enc.wait()
    for tau, v in (('0.4', a), ('1.0', b)):
        idx = list(range(0, n, 24))[:16]
        sheet = Image.new('RGB', (8*S, 2*(S+20)), 'white')
        d = ImageDraw.Draw(sheet)
        for k, i in enumerate(idx):
            x, y = (k % 8)*S, (k//8)*(S+20)
            sheet.paste(Image.fromarray(v[i]), (x, y+20))
            d.text((x+4, y+2), f'step {i*5}', fill='black', font=SMALL)
        sheet.save(D/f'sheets/s{seed}_tau{tau}.png')
print('done')
