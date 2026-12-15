"""Raw OpenGL repro attempt (no MuJoCo): lit translucent quad, drawn twice MuJoCo-style
(depth test on, depth writes off, SRC_ALPHA/ONE_MINUS_SRC_ALPHA), over a lit opaque floor,
perspective camera, into a multisample FBO; resolve; read back. Repeats N times.
usage: MUJOCO_GL=egl python gl_lit_test.py SAMPLES LIGHT(0/1) PASSES(1/2) N [OUT.npz]"""
import sys
import numpy as np
import mujoco  # noqa: F401
from mujoco.egl import GLContext
from OpenGL import GL, GLU

S, LIGHT, PASSES, N = (int(a) for a in sys.argv[1:5])
OUT = sys.argv[5] if len(sys.argv) > 5 else None
W = H = 128
ctx = GLContext(W, H)
ctx.make_current()


def fbo(samples):
    f = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, f)
    for att, fmt in ((GL.GL_COLOR_ATTACHMENT0, GL.GL_RGBA8), (GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_DEPTH24_STENCIL8)):
        rb = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
        if samples:
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, fmt, W, H)
        else:
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, fmt, W, H)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, att, GL.GL_RENDERBUFFER, rb)
    assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
    return f


def quad(z, half, color, nsub=8):
    """Tessellated horizontal quad with upward normals (like MuJoCo's plane/box faces)."""
    GL.glColor4f(*color)
    GL.glNormal3f(0, 0, 1)
    xs = np.linspace(-half, half, nsub+1)
    GL.glBegin(GL.GL_TRIANGLES)
    for i in range(nsub):
        for j in range(nsub):
            a, b, c, d = (xs[i], xs[j]), (xs[i+1], xs[j]), (xs[i+1], xs[j+1]), (xs[i], xs[j+1])
            for p in (a, b, c, a, c, d):
                GL.glVertex3f(p[0], p[1], z)
    GL.glEnd()


draw_fbo = fbo(S)
read_fbo = fbo(0) if S else draw_fbo
out = []
for _ in range(N):
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, draw_fbo)
    GL.glViewport(0, 0, W, H)
    GL.glEnable(GL.GL_MULTISAMPLE) if S else None
    GL.glClearColor(.1, .2, .3, 1)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
    GL.glMatrixMode(GL.GL_PROJECTION); GL.glLoadIdentity(); GLU.gluPerspective(45, 1, .01, 10)
    GL.glMatrixMode(GL.GL_MODELVIEW); GL.glLoadIdentity(); GLU.gluLookAt(.25, -.35, .3, 0, 0, 0, 0, 0, 1)
    GL.glEnable(GL.GL_DEPTH_TEST); GL.glDepthFunc(GL.GL_LEQUAL)
    if LIGHT:
        GL.glEnable(GL.GL_LIGHTING); GL.glEnable(GL.GL_LIGHT0); GL.glEnable(GL.GL_NORMALIZE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0, 0, 2, 1))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (.7, .7, .7, 1)); GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, (.3, .3, .3, 1))
        GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (.2, .2, .2, 1))
        GL.glEnable(GL.GL_COLOR_MATERIAL); GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (.5, .5, .5, 1)); GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 30)
    GL.glDisable(GL.GL_BLEND); GL.glDepthMask(GL.GL_TRUE)
    quad(0., 1., (.6, .6, .6, 1.))                      # opaque floor
    GL.glDepthMask(GL.GL_FALSE); GL.glEnable(GL.GL_BLEND)
    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
    for _ in range(PASSES):                              # translucent pad, drawn twice like MuJoCo
        quad(.012, .1, (.2, .8, .5, .45))
    GL.glDepthMask(GL.GL_TRUE); GL.glDisable(GL.GL_BLEND)
    GL.glDisable(GL.GL_LIGHTING)
    if S:
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, draw_fbo); GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, read_fbo)
        GL.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, read_fbo)
    out.append(np.frombuffer(GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE), np.uint8).reshape(H, W, 3).astype(int))
out = np.array(out)
var = (out.max(0) != out.min(0)).any(-1)
print(f'samples={S} light={LIGHT} passes={PASSES}: varying pixels {int(var.sum())} | renders differing from first '
      f'{int(sum((o != out[0]).any() for o in out))}/{N-1} | max spread {int((out.max(0)-out.min(0)).max())}')
if OUT:
    np.savez(OUT, frames=out[:, ::-1].astype(np.uint8))  # flip: glReadPixels is bottom-up
