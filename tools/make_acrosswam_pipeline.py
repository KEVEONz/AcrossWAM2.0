#!/usr/bin/env python3
"""Create an editable, publication-style AcrossWAM 1.0 pipeline figure.

Outputs:
  - PNG (high resolution)
  - PDF (vector)
  - PPTX (all diagram elements remain editable)

The Matplotlib and PowerPoint renderers share the same logical 16:9 scene.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT.parent / "figure_tools" / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/acrosswam-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.lines import Line2D

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUT_DIR = ROOT / "iclr2027" / "figures" / "acrosswam_pipeline"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PNG_PATH = OUT_DIR / "acrosswam_1_0_pipeline.png"
PDF_PATH = OUT_DIR / "acrosswam_1_0_pipeline.pdf"
PPTX_PATH = OUT_DIR / "acrosswam_1_0_pipeline_editable.pptx"

W, H = 16.0, 9.0


COLORS = {
    "ink": "#14212B",
    "muted": "#5D6872",
    "navy": "#164B73",
    "blue": "#2D73B9",
    "blue_light": "#EAF4FC",
    "blue_panel": "#F6FAFE",
    "cyan": "#33A7B5",
    "cyan_light": "#E8F8F8",
    "purple": "#7B52B9",
    "purple_light": "#F3ECFC",
    "green": "#4D8E39",
    "green_light": "#EEF7E9",
    "orange": "#D97706",
    "orange_light": "#FFF4E5",
    "red": "#C94C3C",
    "gray": "#A9B2BA",
    "gray_light": "#F2F4F6",
    "panel_line": "#AAB7C2",
    "white": "#FFFFFF",
}


def hex_rgb(value: str) -> RGBColor:
    value = value.lstrip("#")
    return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


class BaseCanvas:
    def rect(self, x, y, w, h, fill, line, radius=0.12, lw=1.3, dash=False):
        raise NotImplementedError

    def text(self, x, y, w, h, value, size=10, color=None, bold=False,
             align="center", valign="middle", italic=False, font="Aptos"):
        raise NotImplementedError

    def line(self, points, color, lw=1.4, dash=False, arrow=False):
        raise NotImplementedError

    def circle(self, cx, cy, r, fill, line=None, lw=0.8):
        raise NotImplementedError

    def polygon(self, points, fill, line=None, lw=0.8):
        raise NotImplementedError


class MatplotlibCanvas(BaseCanvas):
    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(16, 9), dpi=200)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.fig.patch.set_facecolor("white")
        self.ax.set_facecolor("white")

    def rect(self, x, y, w, h, fill, line, radius=0.12, lw=1.3, dash=False):
        style = "round,pad=0.004,rounding_size=" + str(radius)
        p = FancyBboxPatch((x, y), w, h, boxstyle=style,
                           facecolor=fill, edgecolor=line, linewidth=lw,
                           linestyle=(0, (4, 3)) if dash else "solid")
        self.ax.add_patch(p)
        return p

    def text(self, x, y, w, h, value, size=10, color=None, bold=False,
             align="center", valign="middle", italic=False, font="DejaVu Sans"):
        ha = {"left": "left", "center": "center", "right": "right"}[align]
        va = {"top": "top", "middle": "center", "bottom": "bottom"}[valign]
        tx = x + (0.04 if align == "left" else w - 0.04 if align == "right" else w / 2)
        ty = y + (0.03 if valign == "top" else h - 0.03 if valign == "bottom" else h / 2)
        return self.ax.text(tx, ty, value, fontsize=size, color=color or COLORS["ink"],
                            fontweight="bold" if bold else "normal",
                            fontstyle="italic" if italic else "normal",
                            ha=ha, va=va, family=font, linespacing=1.02)

    def line(self, points, color, lw=1.4, dash=False, arrow=False):
        for i in range(len(points) - 1):
            a, b = points[i], points[i + 1]
            is_last = i == len(points) - 2
            if arrow and is_last:
                patch = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13,
                                        linewidth=lw, color=color,
                                        linestyle=(0, (4, 3)) if dash else "solid",
                                        shrinkA=0, shrinkB=0)
                self.ax.add_patch(patch)
            else:
                self.ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color,
                                        linewidth=lw,
                                        linestyle=(0, (4, 3)) if dash else "solid"))

    def circle(self, cx, cy, r, fill, line=None, lw=0.8):
        self.ax.add_patch(Circle((cx, cy), r, facecolor=fill,
                                 edgecolor=line or fill, linewidth=lw))

    def polygon(self, points, fill, line=None, lw=0.8):
        self.ax.add_patch(Polygon(points, closed=True, facecolor=fill,
                                  edgecolor=line or fill, linewidth=lw))

    def save(self):
        self.fig.savefig(PNG_PATH, dpi=240, bbox_inches="tight", pad_inches=0.05)
        self.fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.05)
        plt.close(self.fig)


class PowerPointCanvas(BaseCanvas):
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        bg = self.slide.background.fill
        bg.solid()
        bg.fore_color.rgb = hex_rgb(COLORS["white"])

    @staticmethod
    def _dash(line):
        ln = line._get_or_add_ln()
        dash = OxmlElement("a:prstDash")
        dash.set("val", "dash")
        ln.append(dash)

    @staticmethod
    def _arrow(line):
        ln = line._get_or_add_ln()
        head = OxmlElement("a:headEnd")
        head.set("type", "triangle")
        head.set("w", "sm")
        head.set("len", "sm")
        ln.append(head)

    def rect(self, x, y, w, h, fill, line, radius=0.12, lw=1.3, dash=False):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius > 0 else MSO_SHAPE.RECTANGLE
        s = self.slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = hex_rgb(fill)
        s.line.color.rgb = hex_rgb(line)
        s.line.width = Pt(lw)
        if dash:
            self._dash(s.line)
        if radius > 0 and s.adjustments:
            try:
                s.adjustments[0] = min(0.18, max(0.04, radius / max(min(w, h), 0.01)))
            except ValueError:
                pass
        return s

    def text(self, x, y, w, h, value, size=10, color=None, bold=False,
             align="center", valign="middle", italic=False, font="Aptos"):
        box = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.clear()
        tf.margin_left = tf.margin_right = Inches(0.02)
        tf.margin_top = tf.margin_bottom = Inches(0.01)
        tf.word_wrap = True
        tf.vertical_anchor = {
            "top": MSO_ANCHOR.TOP,
            "middle": MSO_ANCHOR.MIDDLE,
            "bottom": MSO_ANCHOR.BOTTOM,
        }[valign]
        p = tf.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        run = p.add_run()
        run.text = value
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = hex_rgb(color or COLORS["ink"])
        return box

    def line(self, points, color, lw=1.4, dash=False, arrow=False):
        for i in range(len(points) - 1):
            a, b = points[i], points[i + 1]
            s = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                                Inches(a[0]), Inches(a[1]),
                                                Inches(b[0]), Inches(b[1]))
            s.line.color.rgb = hex_rgb(color)
            s.line.width = Pt(lw)
            if dash:
                self._dash(s.line)
            if arrow and i == len(points) - 2:
                self._arrow(s.line)

    def circle(self, cx, cy, r, fill, line=None, lw=0.8):
        s = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx-r), Inches(cy-r), Inches(2*r), Inches(2*r))
        s.fill.solid()
        s.fill.fore_color.rgb = hex_rgb(fill)
        s.line.color.rgb = hex_rgb(line or fill)
        s.line.width = Pt(lw)

    def polygon(self, points, fill, line=None, lw=0.8):
        # PowerPoint has no public arbitrary polygon API; use an editable freeform.
        builder = self.slide.shapes.build_freeform(Inches(points[0][0]), Inches(points[0][1]))
        builder.add_line_segments([(Inches(x), Inches(y)) for x, y in points[1:]], close=True)
        s = builder.convert_to_shape()
        s.fill.solid()
        s.fill.fore_color.rgb = hex_rgb(fill)
        s.line.color.rgb = hex_rgb(line or fill)
        s.line.width = Pt(lw)

    def save(self):
        self.prs.save(PPTX_PATH)


def label_tag(c, x, y, w, value, fill, fg=COLORS["white"]):
    c.rect(x, y, w, 0.34, fill, fill, radius=0.17, lw=0.8)
    c.text(x, y, w, 0.34, value, 9, fg, bold=True)


def stage_header(c, n, title, x, y, accent):
    c.rect(x, y, 0.72, 0.42, accent, accent, radius=0.12, lw=0.5)
    c.text(x, y, 0.72, 0.42, f"STAGE {n}", 9.5, COLORS["white"], bold=True)
    c.text(x + 0.86, y - 0.01, 4.6, 0.44, title, 15.5, COLORS["ink"], bold=True, align="left")


def module(c, x, y, w, h, title, subtitle="", fill=None, line=None, title_size=11.5):
    fill = fill or COLORS["white"]
    line = line or COLORS["navy"]
    c.rect(x, y, w, h, fill, line, radius=0.13, lw=1.45)
    if subtitle:
        c.text(x + 0.08, y + 0.10, w - 0.16, h * 0.50, title, title_size, COLORS["ink"], bold=True)
        c.text(x + 0.08, y + h * 0.56, w - 0.16, h * 0.25, subtitle, 8.1, COLORS["muted"])
    else:
        c.text(x + 0.08, y + 0.08, w - 0.16, h - 0.16, title, title_size, COLORS["ink"], bold=True)


def snowflake(c, x, y):
    c.circle(x, y, 0.13, COLORS["white"], COLORS["blue"], 1.0)
    c.text(x - 0.12, y - 0.13, 0.24, 0.26, "✣", 10, COLORS["blue"], bold=True)


def feature_grid(c, x, y, label, accent=COLORS["blue"], w=1.05, h=0.72):
    c.rect(x, y, w, h, COLORS["white"], COLORS["gray"], radius=0.10, lw=1.0)
    palette = ["#6C83B5", "#5AA1D5", "#82B95A", "#F0BB42", "#9B72C5", "#53B9A5", "#E7646B", "#F1947D"]
    cols, rows = 5, 2
    cw, ch = (w - 0.16) / cols, (h - 0.16) / rows
    for r in range(rows):
        for k in range(cols):
            col = palette[(r * cols + k) % len(palette)]
            c.rect(x + 0.08 + k * cw, y + 0.08 + r * ch, cw - 0.035, ch - 0.035,
                   col, col, radius=0.015, lw=0.2)
    c.text(x - 0.08, y - 0.33, w + 0.16, 0.28, label, 9.0, accent, bold=True)


def latent_tokens(c, x, y, label, accent=COLORS["purple"], count=4, w=0.95):
    c.text(x - 0.15, y - 0.38, w + 0.30, 0.30, label, 9.0, accent, bold=True)
    c.rect(x, y, w, 0.62, COLORS["white"], accent, radius=0.11, lw=1.25)
    gap = 0.07
    tw = (w - gap * (count + 1)) / count
    for i in range(count):
        c.rect(x + gap + i * (tw + gap), y + 0.12, tw, 0.38,
               accent, accent, radius=0.045, lw=0.6)


def robot_tile(c, x, y, w, h, label, cloth_shift=0.0):
    c.rect(x, y, w, h, "#FCFDFE", COLORS["gray"], radius=0.11, lw=1.0)
    c.rect(x + 0.10, y + 0.10, w - 0.20, h - 0.20, "#E6EBEF", "#D0D7DD", radius=0.05, lw=0.5)
    # table / workspace
    c.rect(x + w * 0.31, y + h * 0.21, w * 0.38, h * 0.58,
           "#F7F7F4", "#C7CDD1", radius=0.03, lw=0.5)
    # bimanual arms
    for side in (-1, 1):
        sx = x + (0.18 if side < 0 else w - 0.18)
        sy = y + h * 0.32
        ex = x + w * (0.40 if side < 0 else 0.60)
        ey = y + h * 0.56
        mx = (sx + ex) / 2 + side * 0.07
        my = y + h * 0.42
        c.line([(sx, sy), (mx, my), (ex, ey)], COLORS["ink"], lw=2.6)
        c.circle(sx, sy, 0.055, COLORS["ink"])
        c.circle(mx, my, 0.045, COLORS["gray"], COLORS["ink"], 0.6)
        c.circle(ex, ey, 0.035, COLORS["red"])
    # deformable object / towel
    cx = x + w * (0.50 + cloth_shift)
    cy = y + h * 0.58
    c.polygon([(cx - 0.18, cy - 0.07), (cx + 0.11, cy - 0.10),
               (cx + 0.20, cy + 0.09), (cx - 0.12, cy + 0.12)],
              "#AFCBDD", "#7199B1", 0.7)
    c.text(x - 0.03, y + h + 0.04, w + 0.06, 0.31, label, 8.7, COLORS["muted"])


def query_bank(c, x, y, w, title, accent, n=6):
    c.rect(x, y, w, 0.72, COLORS["white"], accent, radius=0.12, lw=1.2)
    c.text(x + 0.08, y + 0.04, w - 0.16, 0.24, title, 8.8, accent, bold=True, align="left")
    token_w, gap = 0.18, 0.06
    start = x + 0.10
    for i in range(n):
        c.rect(start + i * (token_w + gap), y + 0.36, token_w, 0.23,
               accent if i < 5 else COLORS["white"], accent, radius=0.04, lw=1.0)
    c.text(x + w - 0.34, y + 0.31, 0.25, 0.30, "…", 12, accent, bold=True)


def loss_badge(c, x, y, w, value, accent):
    c.rect(x, y, w, 0.38, COLORS["white"], accent, radius=0.10, lw=1.0, dash=True)
    c.text(x + 0.06, y, w - 0.12, 0.38, value, 8.7, accent, bold=True)


def arrow(c, points, color=COLORS["navy"], lw=1.5, dash=False):
    c.line(points, color, lw, dash, arrow=True)


def draw_scene(c: BaseCanvas):
    # Title and legend
    c.text(0.55, 0.16, 3.7, 0.42, "AcrossWAM 1.0", 20, COLORS["ink"], bold=True, align="left")
    c.text(3.86, 0.19, 5.2, 0.36, "Latent world–action interface", 11.2, COLORS["muted"], align="left")
    c.line([(11.35, 0.38), (11.85, 0.38)], COLORS["navy"], 1.6, False)
    c.text(11.89, 0.23, 1.22, 0.30, "inference path", 8.2, COLORS["muted"], align="left")
    c.line([(13.20, 0.38), (13.70, 0.38)], COLORS["purple"], 1.5, True)
    c.text(13.75, 0.23, 1.55, 0.30, "training only", 8.2, COLORS["muted"], align="left")
    c.circle(15.22, 0.38, 0.10, COLORS["blue_light"], COLORS["blue"], 0.8)
    c.text(15.08, 0.25, 0.28, 0.26, "✣", 8.2, COLORS["blue"], bold=True)
    c.text(15.34, 0.23, 0.50, 0.30, "frozen", 8.2, COLORS["muted"], align="left")

    # Main panels
    c.rect(0.35, 0.76, 15.30, 3.20, COLORS["blue_panel"], COLORS["panel_line"], radius=0.18, lw=1.05)
    c.rect(0.35, 4.12, 15.30, 4.50, "#FFFDF9", COLORS["panel_line"], radius=0.18, lw=1.05)
    stage_header(c, 1, "Latent world model learning", 0.58, 0.96, COLORS["navy"])
    stage_header(c, 2, "Policy learning & inference", 0.58, 4.32, COLORS["purple"])

    # -------- Stage 1 --------
    robot_tile(c, 0.70, 1.72, 1.20, 0.92, "current  oₜ", cloth_shift=-0.05)
    robot_tile(c, 0.70, 2.82, 1.20, 0.92, "future  oₜ₊Δ", cloth_shift=0.06)
    c.text(0.78, 1.47, 1.05, 0.23, "transition pair", 8.8, COLORS["muted"], bold=True)

    module(c, 2.35, 1.78, 1.25, 1.66, "Frozen\nDINOv3", "shared encoder", COLORS["blue_light"], COLORS["blue"], 12.0)
    snowflake(c, 3.37, 1.98)
    feature_grid(c, 4.12, 1.60, "current feature  hₜ")
    feature_grid(c, 4.12, 2.75, "future target  hₜ₊Δ")
    module(c, 5.75, 1.88, 1.60, 1.45, "Inverse-dynamics\nQ-Former", "transition encoder", COLORS["gray_light"], COLORS["muted"], 10.8)
    latent_tokens(c, 8.02, 2.22, "teacher z*  (32-D)", COLORS["purple"], 4, 0.98)
    module(c, 9.72, 1.88, 1.72, 1.45, "Latent world\ndecoder", "12 transformer blocks", COLORS["orange_light"], COLORS["orange"], 11.0)
    feature_grid(c, 12.38, 2.18, "predicted future  ĥₜ₊Δ", COLORS["orange"])

    arrow(c, [(1.90, 2.18), (2.35, 2.18)])
    arrow(c, [(1.90, 3.22), (2.35, 3.22)])
    arrow(c, [(3.60, 2.06), (4.12, 2.06)])
    arrow(c, [(3.60, 3.12), (4.12, 3.12)])
    arrow(c, [(5.17, 1.96), (5.48, 1.96), (5.48, 2.26), (5.75, 2.26)])
    arrow(c, [(5.17, 3.12), (5.48, 3.12), (5.48, 2.94), (5.75, 2.94)])
    arrow(c, [(7.35, 2.60), (8.02, 2.60)])
    arrow(c, [(9.00, 2.53), (9.72, 2.53)])
    arrow(c, [(5.17, 1.56), (9.10, 1.56), (9.10, 2.13), (9.72, 2.13)])
    arrow(c, [(11.44, 2.60), (12.38, 2.60)])

    loss_badge(c, 7.75, 3.41, 1.55, "state grounding", COLORS["purple"])
    arrow(c, [(8.51, 2.84), (8.51, 3.41)], COLORS["purple"], 1.15, True)
    loss_badge(c, 11.36, 3.44, 2.25, "future-feature supervision", COLORS["blue"])
    c.line([(4.64, 3.47), (4.64, 3.78), (12.49, 3.78), (12.49, 3.06)], COLORS["blue"], 1.1, True, True)

    # -------- Stage 2 input and backbone --------
    c.text(0.75, 5.02, 2.10, 0.28, "current observations", 8.8, COLORS["muted"], bold=True)
    robot_tile(c, 0.70, 5.35, 1.08, 0.80, "main view", cloth_shift=-0.03)
    robot_tile(c, 1.92, 5.35, 0.86, 0.80, "wrist / aux.", cloth_shift=0.08)
    c.rect(0.72, 6.65, 2.05, 0.66, COLORS["green_light"], COLORS["green"], radius=0.15, lw=1.2)
    c.text(0.82, 6.75, 1.85, 0.46, "“fold the towel”", 10.2, COLORS["green"], bold=True)
    c.rect(0.72, 7.58, 2.05, 0.48, COLORS["gray_light"], COLORS["gray"], radius=0.12, lw=1.0)
    c.text(0.82, 7.65, 1.85, 0.32, "robot state  sₜ  (optional)", 7.9, COLORS["muted"], bold=True)

    module(c, 3.30, 5.05, 3.35, 1.20, "VLM / VAM backbone", "Qwen-VL or compatible backbone adapter", "#E7F2FA", COLORS["navy"], 13.2)
    label_tag(c, 3.56, 6.42, 1.22, "ACT queries", COLORS["purple"])
    query_bank(c, 3.35, 6.82, 2.00, "transition context", COLORS["purple"], 6)
    label_tag(c, 5.25, 6.42, 1.18, "flow queries", COLORS["cyan"])
    query_bank(c, 5.35, 6.82, 1.95, "action context", COLORS["cyan"], 6)

    arrow(c, [(1.78, 5.76), (3.30, 5.76)])
    arrow(c, [(2.78, 5.76), (3.30, 5.76)])
    arrow(c, [(2.77, 6.98), (3.12, 6.98), (3.12, 6.05), (3.30, 6.05)], COLORS["green"])
    arrow(c, [(2.77, 7.82), (3.03, 7.82), (3.03, 6.17), (3.30, 6.17)], COLORS["muted"])
    arrow(c, [(4.16, 6.25), (4.16, 6.82)], COLORS["purple"])
    arrow(c, [(5.84, 6.25), (5.84, 6.82)], COLORS["cyan"])

    # ACT latent path + training teacher
    latent_tokens(c, 7.68, 5.16, "", COLORS["purple"], 4, 0.98)
    c.text(7.48, 4.96, 1.38, 0.20, "predicted latent  ẑₜ", 8.3, COLORS["purple"], bold=True)
    module(c, 6.92, 6.05, 1.58, 0.80, "Latent predictor", "ACT → 32-D", COLORS["purple_light"], COLORS["purple"], 9.4)
    arrow(c, [(5.35, 7.18), (6.60, 7.18), (6.60, 6.45), (6.92, 6.45)], COLORS["purple"])
    arrow(c, [(8.50, 6.45), (8.66, 6.45), (8.66, 5.78)], COLORS["purple"])

    c.rect(6.72, 7.78, 2.32, 0.50, COLORS["purple_light"], COLORS["purple"], radius=0.13, lw=1.0, dash=True)
    c.text(6.82, 7.83, 2.12, 0.38, "teacher z*  (Stage 1)", 8.5, COLORS["purple"], bold=True)
    c.line([(8.82, 7.78), (8.82, 7.12), (8.18, 7.12), (8.18, 5.78)], COLORS["purple"], 1.15, True, True)
    loss_badge(c, 8.95, 6.88, 1.34, "distillation", COLORS["purple"])

    # Current visual feature and world decoder
    module(c, 9.32, 5.12, 1.08, 0.72, "DINOv3", "frozen", COLORS["blue_light"], COLORS["blue"], 9.6)
    snowflake(c, 10.20, 5.27)
    feature_grid(c, 9.36, 6.22, "current feature  hₜ", COLORS["blue"], 1.00, 0.66)
    arrow(c, [(1.78, 5.52), (2.98, 5.52), (2.98, 4.91), (9.86, 4.91), (9.86, 5.12)], COLORS["blue"])
    arrow(c, [(9.86, 5.84), (9.86, 6.22)], COLORS["blue"])

    module(c, 10.82, 5.48, 1.56, 1.30, "Latent world\ndecoder", "retained from Stage 1", COLORS["orange_light"], COLORS["orange"], 10.4)
    arrow(c, [(10.36, 6.55), (10.82, 6.55)])
    arrow(c, [(8.66, 5.47), (10.50, 5.47), (10.50, 5.90), (10.82, 5.90)], COLORS["purple"])
    feature_grid(c, 12.77, 5.78, "", COLORS["orange"], 1.03, 0.72)
    c.text(12.45, 5.48, 1.68, 0.24, "visual subgoal  ĥₜ₊Δ", 8.3, COLORS["orange"], bold=True)
    arrow(c, [(12.38, 6.14), (12.77, 6.14)])

    # Action expert
    c.rect(14.20, 5.22, 1.10, 2.10, COLORS["green_light"], COLORS["green"], radius=0.13, lw=1.45)
    c.text(14.28, 5.31, 0.94, 0.78, "Flow-DiT\naction\nexpert", 8.0, COLORS["ink"], bold=True)
    # internal transformer stripes
    for i, lab in enumerate(["self-attn.", "cross-attn.", "FFN"]):
        yy = 6.16 + i * 0.31
        c.rect(14.30, yy, 0.82, 0.22, COLORS["white"], COLORS["green"], radius=0.04, lw=0.75)
        c.text(14.32, yy, 0.78, 0.22, lab, 6.6, COLORS["green"])
    arrow(c, [(13.80, 6.14), (14.20, 6.14)], COLORS["orange"])
    arrow(c, [(7.30, 7.18), (13.88, 7.18), (13.88, 6.76), (14.20, 6.76)], COLORS["cyan"])

    # Gaussian noise and action chunk
    c.rect(14.16, 7.70, 1.18, 0.50, COLORS["gray_light"], COLORS["gray"], radius=0.11, lw=1.0)
    for rr in range(2):
        for cc in range(6):
            c.circle(14.29 + cc * 0.17, 7.83 + rr * 0.17, 0.025, COLORS["muted"])
    c.text(14.06, 8.22, 1.38, 0.24, "Gaussian noise", 7.9, COLORS["muted"])
    arrow(c, [(14.75, 7.70), (14.75, 7.32)], COLORS["muted"])

    c.text(13.82, 4.42, 1.72, 0.30, "action chunk  aₜ:ₜ₊H", 9.3, COLORS["green"], bold=True)
    for i in range(6):
        c.rect(14.08 + i * 0.23, 4.72, 0.17, 0.25, COLORS["green"], COLORS["green"], radius=0.04, lw=0.7)
    c.text(15.45, 4.67, 0.24, 0.28, "…", 12, COLORS["green"], bold=True)
    arrow(c, [(14.75, 5.22), (14.75, 4.97)], COLORS["green"])

    # Footer contract and loss
    c.rect(9.58, 7.82, 3.92, 0.48, COLORS["white"], COLORS["navy"], radius=0.13, lw=1.0)
    c.text(9.69, 7.86, 3.70, 0.38,
           "stable interface: context · 32-D latent · DINOv3 tokens",
           8.0, COLORS["navy"], bold=True)
    c.text(3.16, 8.25, 4.50, 0.22,
           "L = Lflow  +  λp Lfuture  +  λd Ldistill",
           10.0, COLORS["muted"], italic=True)


def validate_pptx(path: Path):
    from zipfile import ZipFile
    with ZipFile(path) as zf:
        names = set(zf.namelist())
        required = {"[Content_Types].xml", "ppt/presentation.xml", "ppt/slides/slide1.xml"}
        missing = required - names
        if missing:
            raise RuntimeError(f"Invalid PPTX; missing {sorted(missing)}")
        slide_xml = zf.read("ppt/slides/slide1.xml")
        if slide_xml.count(b"<p:sp>") < 40:
            raise RuntimeError("PPTX does not contain enough editable shapes")


def main():
    mpl = MatplotlibCanvas()
    draw_scene(mpl)
    mpl.save()

    ppt = PowerPointCanvas()
    draw_scene(ppt)
    ppt.save()
    validate_pptx(PPTX_PATH)

    print(PNG_PATH)
    print(PDF_PATH)
    print(PPTX_PATH)


if __name__ == "__main__":
    main()
