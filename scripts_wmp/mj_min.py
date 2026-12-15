"""Minimal MuJoCo scene to bisect the MSAA + transparency nondeterminism.
usage: MUJOCO_GL=egl python mj_min.py VARIANT [N]
Renders the same scene N times in one process (offsamples=4, 128x128) and reports varying pixels."""
import sys
import numpy as np
import mujoco

V = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
floor = '<geom type="plane" size="1 1 .01" rgba=".6 .6 .6 1"/>'
if 'boxfloor' in V:
    floor = '<geom type="box" size="1 1 .01" pos="0 0 -.01" rgba=".6 .6 .6 1"/>'
if 'nofloor' in V:
    floor = ''
alpha = '1' if 'opaque' in V else '.45'
light = '' if 'nolight' in V else '<light pos="0 0 2" dir="0 0 -1" castshadow="false"/>'
head = '<headlight active="0"/>' if 'nohead' in V else '<headlight ambient=".3 .3 .3" diffuse=".6 .6 .6"/>'
xml = f"""<mujoco><visual><quality offsamples="{0 if 'msaa0' in V else 4}"/>{head}</visual>
<worldbody>{light}{floor}
<geom type="box" size=".1 .1 .002" pos="0 0 .01" rgba=".2 .8 .5 {alpha}" contype="0" conaffinity="0"/>
<camera name="c" pos=".25 -.35 .3" xyaxes="1 .6 0 -.3 .5 1"/>
</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 128, 128)
opt = mujoco.MjvOption()
out = []
for _ in range(N):
    r.update_scene(d, camera='c', scene_option=opt)
    if 'additive' in V:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_ADDITIVE] = 1
    for f in ('SHADOW', 'REFLECTION', 'SKYBOX', 'FOG', 'HAZE'):
        if f.lower() in V:
            r.scene.flags[getattr(mujoco.mjtRndFlag, f'mjRND_{f}')] = 0
    out.append(r.render().astype(int))
out = np.array(out)
var = (out.max(0) != out.min(0)).any(-1)
print(f'{V:40s} varying pixels {int(var.sum()):4d} | renders differing from first {int(sum((o != out[0]).any() for o in out))}/{N-1}')
