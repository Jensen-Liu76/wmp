"""Minimal OpenGL test, no MuJoCo scene: is alpha blending into a multisample buffer reproducible?
Draws an opaque per-vertex-colored quad, then a translucent quad over part of it, into an FBO
with S samples; resolves with glBlitFramebuffer; reads pixels. Repeats N times in one context.
usage: MUJOCO_GL=egl python gl_blend_test.py SAMPLES BLEND(0/1) N"""
import sys
import numpy as np
import mujoco  # noqa: F401  (sets up PyOpenGL for EGL via MUJOCO_GL)
from mujoco.egl import GLContext
from OpenGL import GL

S, BLEND, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
W = H = 128
ctx = GLContext(W, H)
ctx.make_current()


def fbo(samples):
    f = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, f)
    c, d = GL.glGenRenderbuffers(2)
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, c)
    if samples:
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, GL.GL_RGBA8, W, H)
    else:
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, W, H)
    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, c)
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, d)
    if samples:
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, GL.GL_DEPTH24_STENCIL8, W, H)
    else:
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, W, H)
    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, d)
    assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
    return f


draw_fbo = fbo(S)
read_fbo = fbo(0) if S else draw_fbo
out = []
for _ in range(N):
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, draw_fbo)
    GL.glViewport(0, 0, W, H)
    if S:
        GL.glEnable(GL.GL_MULTISAMPLE)
    GL.glClearColor(.1, .2, .3, 1)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
    GL.glDisable(GL.GL_BLEND)
    GL.glBegin(GL.GL_QUADS)  # opaque background with a smooth colour gradient
    for (x, y), col in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((.9, .1, .2), (.2, .8, .1), (.1, .3, .9), (.7, .7, .2))):
        GL.glColor4f(*col, 1.)
        GL.glVertex2f(x, y)
    GL.glEnd()
    if BLEND:
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
    GL.glBegin(GL.GL_QUADS)  # translucent quad (alpha .45, like the goal pad), not pixel-aligned
    for x, y in ((-.63, -.41), (.57, -.52), (.71, .66), (-.48, .59)):
        GL.glColor4f(.2, .8, .5, .45)
        GL.glVertex2f(x, y)
    GL.glEnd()
    GL.glDisable(GL.GL_BLEND)
    if S:
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, draw_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, read_fbo)
        GL.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, read_fbo)
    px = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    out.append(np.frombuffer(px, np.uint8).reshape(H, W, 3).astype(int))
out = np.array(out)
var = (out.max(0) != out.min(0)).any(-1)
print(f'samples={S} blend={BLEND}: renders {N}, pixels that vary {int(var.sum())}/{W*H}, '
      f'renders differing from the first {int(sum((o != out[0]).any() for o in out))}/{N - 1}, max spread {int((out.max(0)-out.min(0)).max())}')
ctx.free()
