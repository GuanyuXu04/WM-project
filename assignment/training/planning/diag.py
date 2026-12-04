"""Diagnostic-only rendering for evaluation videos. Nothing here is ever fed to a model.

DiagRenderer is a second, long-lived MuJoCo renderer at a higher resolution than the 128 px
agent input, so grasp details are visible. It can also draw 3D markers (e.g. a subgoal's
grasp point or predicted candidate paths) into both camera views, and render an arbitrary
MjData (e.g. a "ghost" copy of the scene with the hand moved to a subgoal pose).
hud() writes text lines onto an image; truth() summarizes privileged state for the HUD/log.
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cube_pick.env import CAMERAS


class DiagRenderer:
    def __init__(self, env, size=384):
        self.env, self.size = env, int(size)
        g = env.model.vis.global_
        # The offscreen buffer (640x480 in this model) bounds the render size.
        g.offwidth, g.offheight = max(g.offwidth, self.size), max(g.offheight, self.size)
        self.renderer = mujoco.Renderer(env.model, height=self.size, width=self.size)

    def render(self, data=None, markers=()):
        """Tiled front|side (size, 2*size, 3) uint8 view of `data` (default: the live env)."""
        frames = []
        for camera in CAMERAS:
            self.renderer.update_scene(self.env.data if data is None else data, camera=camera,
                                       scene_option=getattr(self.env, 'visual_options', None))
            for marker in markers:
                add_marker(self.renderer.scene, **marker)
            frames.append(self.renderer.render().copy())
        return np.concatenate(frames, axis=1)

    def close(self):
        self.renderer.close()


SHAPES = dict(sphere=mujoco.mjtGeom.mjGEOM_SPHERE, box=mujoco.mjtGeom.mjGEOM_BOX,
              capsule=mujoco.mjtGeom.mjGEOM_CAPSULE)


def add_marker(scene, pos, size=.01, rgba=(1., .2, .2, .6), shape='sphere'):
    """Append one visual-only geom to an MjvScene (after update_scene, before render)."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], SHAPES[shape], np.full(3, float(size)),
                        np.asarray(pos, np.float64), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def _font_file(bold=False):
    """DejaVu Sans from matplotlib's bundled fonts (None: fall back to PIL's default font)."""
    try:
        import matplotlib
    except ImportError:
        return None
    from pathlib import Path
    path = Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf'/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    return str(path) if path.exists() else None


class _Glyphs:
    """A font at one size with cached rendered lines.

    FreeType rendering costs a few ms per line; video frames repeat most lines, so each distinct
    line is rasterized once and then only alpha-blended.
    """
    cache = {}

    def __init__(self, size, bold=False):
        path = _font_file(bold)
        self.font = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
        ascent, descent = self.font.getmetrics()
        self.height = ascent+descent
        self.lines, self.wraps = {}, {}

    @classmethod
    def get(cls, size, bold=False):
        if (size, bold) not in cls.cache:
            cls.cache[size, bold] = cls(size, bold)
        return cls.cache[size, bold]

    def line(self, text):
        """(height, width, 1) alpha mask of one text line."""
        if text not in self.lines:
            if len(self.lines) > 4096:
                self.lines.clear()
            image = Image.new('L', (max(1, int(np.ceil(self.font.getlength(text))))+2, self.height), 0)
            ImageDraw.Draw(image).text((1, 0), text, font=self.font, fill=255)
            self.lines[text] = np.asarray(image, np.float32)[..., None]/255
        return self.lines[text]

    def wrap(self, text, width):
        """Greedy word wrap to `width` pixels."""
        if (text, width) not in self.wraps:
            if len(self.wraps) > 4096:
                self.wraps.clear()
            lines, current = [], ''
            for word in text.split(' '):
                candidate = f'{current} {word}' if current else word
                if current and self.font.getlength(candidate) > width:
                    lines.append(current)
                    current = word
                else:
                    current = candidate
            self.wraps[text, width] = lines+[current]
        return self.wraps[text, width]


def _blit(image, mask, x, y, color):
    """Alpha-blend a text mask of `color` into uint8 `image` at (x, y), clipped to the image."""
    hh, ww = min(mask.shape[0], image.shape[0]-y), min(mask.shape[1], image.shape[1]-x)
    if hh > 0 and ww > 0 and x >= 0 and y >= 0:
        patch = image[y:y+hh, x:x+ww].astype(np.float32)
        image[y:y+hh, x:x+ww] = (patch+(np.asarray(color, np.float32)-patch)*mask[:hh, :ww]).astype(np.uint8)


def hud(image, lines, size=None, origin=(6, 4), color=(255, 255, 255), background=(0, 0, 0, 150)):
    """Draw text lines on a translucent box at `origin` (default: top-left corner)."""
    glyphs = _Glyphs.get(size or max(12, image.shape[0]//26))
    lines = [str(line) for line in lines if line is not None]
    step = glyphs.height+1
    masks = [glyphs.line(line) for line in lines]
    width = max((m.shape[1] for m in masks), default=0)
    x, y = origin
    h, w = image.shape[:2]
    x0, y0 = max(0, x-4), max(0, y-2)
    x1, y1 = min(w, x+width+4), min(h, y+len(lines)*step+2)
    if x1 <= x0 or y1 <= y0:
        return image
    out = image.copy()
    alpha = background[3]/255 if len(background) > 3 else 1.
    out[y0:y1, x0:x1] = (out[y0:y1, x0:x1].astype(np.float32)*(1-alpha)
                         + np.asarray(background[:3], np.float32)*alpha).astype(np.uint8)
    for i, m in enumerate(masks):
        _blit(out, m, x, y+i*step, color)
    return out


# Text-panel styles: font size, weight, colour, extra space before the item.
STYLES = dict(
    heading=dict(size=14, bold=True, color=(125, 155, 225), before=16),
    title=dict(size=19, bold=True, color=(242, 242, 242), before=0),
    strong=dict(size=18, bold=True, color=(242, 242, 242), before=2),
    body=dict(size=17, bold=False, color=(225, 225, 228), before=2),
    muted=dict(size=15, bold=False, color=(158, 162, 175), before=2),
    note=dict(size=15, bold=True, color=(255, 196, 90), before=2),
    alert=dict(size=17, bold=True, color=(255, 105, 105), before=2),
)
PANEL_BG = (24, 26, 33)


def text_panel(width, height, items, pad=16, background=PANEL_BG):
    """Solid panel with word-wrapped text, laid out top to bottom.

    items: (style, text) or (style, text, colour) with style in STYLES, or
           ('swatches', [(colour, label), ...], columns) for a colour legend.
    """
    panel = np.empty((height, width, 3), np.uint8)
    panel[:] = background
    y, inner = pad-STYLES['heading']['before'], width-2*pad
    for item in items:
        if item[0] == 'swatches':
            _, entries, columns = item
            glyphs = _Glyphs.get(STYLES['muted']['size'])
            col_w = inner//columns
            y += 4
            for i, (color, label) in enumerate(entries):
                row, col = divmod(i, columns)
                x0, y0 = pad+col*col_w, y+row*(glyphs.height+3)
                box = glyphs.height-6
                panel[y0+3:y0+3+box, x0:x0+box] = color
                _blit(panel, glyphs.line(label), x0+box+6, y0, STYLES['muted']['color'])
            y += -(-len(entries)//columns)*(glyphs.height+3)
            continue
        style = STYLES[item[0]]
        color = item[2] if len(item) > 2 else style['color']
        glyphs = _Glyphs.get(style['size'], style['bold'])
        y += style['before']
        for line in glyphs.wrap(str(item[1]), inner):
            _blit(panel, glyphs.line(line), pad, y, color)
            y += glyphs.height+1
    return panel


def title_bar(width, height, text, color=(225, 225, 228), background=(36, 39, 48)):
    """A thin labelled bar to put above an image (keeps text off the camera view)."""
    bar = np.empty((height, width, 3), np.uint8)
    bar[:] = background
    glyphs = _Glyphs.get(max(10, height-10), True)
    _blit(bar, glyphs.line(text), 8, (height-glyphs.height)//2, color)
    return bar


def border(image, color, width=5):
    out = image.copy()
    out[:width], out[-width:], out[:, :width], out[:, -width:] = color, color, color, color
    return out


def upscale(image, height, width):
    """Nearest-neighbour resize for low-resolution panels (e.g. 128 px subgoal images)."""
    return np.asarray(Image.fromarray(image).resize((width, height), Image.NEAREST))


def truth(env):
    """Privileged summary of the live state, for the HUD and block log only."""
    from assignment.training.data.signals import row_hand_parts, row_lifted
    row = env.history[-1]
    parts, _ = row_hand_parts(row)
    return dict(held=[int(i) for i in np.flatnonzero(row_lifted(row))],
                touched=[int(i) for i in np.flatnonzero(parts >= 2)],
                ground=[int(i) for i in np.flatnonzero(row['object_ground_contacts'] > 0)])


def fmt(value):
    return f'{value:.3g}' if isinstance(value, float) else str(value)
