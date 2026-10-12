#!/usr/bin/env python3
"""Generate an editable AcrossWAM2.0 two-stage architecture diagram.

The composition follows the visual grammar of the user-provided AcrossWAM
pipeline: two dashed stages, token grids, a dark VLM backbone and a stacked
action expert. All PowerPoint elements remain editable.
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT.parent / "figure_tools" / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUT = ROOT / "docs" / "figures" / "wam2_pipeline_v2"
OUT.mkdir(parents=True, exist_ok=True)
PPTX_PATH = OUT / "AcrossWAM2.0_model_architecture_v2.pptx"
PNG_PATH = OUT / "AcrossWAM2.0_model_architecture_v2.png"
VALIDATION_PATH = OUT / "validation.json"

W, H, SCALE = 1600, 900, 2
COLORS = {
    "bg": "FCFDFE",
    "ink": "172033",
    "muted": "5E6B7D",
    "border": "3F4854",
    "line": "C9D2DD",
    "blue": "0A4D7C",
    "blue2": "156BA3",
    "blue_soft": "E8F4FB",
    "navy": "063C61",
    "teal": "0F8F8B",
    "teal_soft": "E9F8F6",
    "purple": "7A47B5",
    "purple_soft": "F5EFFB",
    "green": "3E8A2C",
    "green_soft": "EFF8EB",
    "orange": "E05A24",
    "orange_soft": "FFF4EC",
    "gray": "7B8490",
    "gray_soft": "F2F4F7",
    "white": "FFFFFF",
    "yellow": "F1B72C",
    "pink": "E74677",
}
TOKEN_COLORS = ["gray", "yellow", "green", "purple", "teal", "blue2", "pink", "orange"]


def rgb(key_or_hex: str) -> RGBColor:
    value = COLORS.get(key_or_hex, key_or_hex)
    return RGBColor.from_string(value)


prs = Presentation()
prs.slide_width = Inches(16)
prs.slide_height = Inches(9)
prs.core_properties.title = "AcrossWAM2.0 Model Architecture"
prs.core_properties.subject = "Cross-VLM residual world-action model"
prs.core_properties.author = "KEVEONz"
prs.core_properties.keywords = "AcrossWAM2.0, architecture, residual world model, VAM2.0"
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = rgb("bg")

preview = Image.new("RGB", (W * SCALE, H * SCALE), "#" + COLORS["bg"])
draw = ImageDraw.Draw(preview)
font_buffer = fitz.Font("cjk").buffer
overflow = []


def get_font(size: int):
    return ImageFont.truetype(io.BytesIO(font_buffer), size * SCALE)


def text(x, y, w, h, value, size=16, color="ink", bold=False,
         align="left", valign="top", italic=False, check=True):
    lines = value.split("\n")
    fnt = get_font(size)
    line_step = size * 1.24
    widths = [draw.textlength(line, font=fnt) / SCALE for line in lines]
    if check and ((widths and max(widths) > w + 3) or len(lines) * line_step > h + 6):
        overflow.append({"text": value, "required_width": round(max(widths), 1),
                         "box": [w, h], "font": size})

    box = slide.shapes.add_textbox(Inches(x / 100), Inches(y / 100),
                                   Inches(w / 100), Inches(h / 100))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = False
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE}[valign]
    for index, line_text in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                               "right": PP_ALIGN.RIGHT}[align]
        paragraph.space_before = paragraph.space_after = Pt(0)
        paragraph.line_spacing = Pt(line_step * .72)
        run = paragraph.add_run()
        run.text = line_text
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(size * .72)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = rgb(color)
        east = OxmlElement("a:ea")
        east.set("typeface", "Microsoft YaHei")
        run._r.get_or_add_rPr().append(east)

    base_y = y if valign == "top" else y + (h - len(lines) * line_step) / 2
    for index, line_text in enumerate(lines):
        line_w = widths[index]
        tx = x if align == "left" else x + (w - line_w) / 2 if align == "center" else x + w - line_w
        draw.text((tx * SCALE, (base_y + index * line_step) * SCALE), line_text,
                  font=fnt, fill="#" + COLORS[color],
                  stroke_width=1 if bold else 0)
    return box


def rect(x, y, w, h, fill="white", stroke="line", radius=10,
         width=1, dashed=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x / 100), Inches(y / 100),
                                   Inches(w / 100), Inches(h / 100))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(stroke)
    shape.line.width = Pt(width * .72)
    line_xml = shape.line._get_or_add_ln()
    if dashed:
        dash = OxmlElement("a:prstDash")
        dash.set("val", "dash")
        line_xml.append(dash)
    if radius and shape.adjustments:
        shape.adjustments[0] = min(.14, radius / min(w, h))

    bounds = (x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE)
    if dashed:
        draw.rounded_rectangle(bounds, radius=radius * SCALE,
                               fill="#" + COLORS[fill])
        # Pillow's rounded_rectangle has no dashed stroke. Draw a clean dash pattern.
        dash_len, gap = 10 * SCALE, 7 * SCALE
        left, top, right, bottom = bounds
        for start in range(left + radius * SCALE, right - radius * SCALE, dash_len + gap):
            draw.line([(start, top), (min(start + dash_len, right - radius * SCALE), top)],
                      fill="#" + COLORS[stroke], width=width * SCALE)
            draw.line([(start, bottom), (min(start + dash_len, right - radius * SCALE), bottom)],
                      fill="#" + COLORS[stroke], width=width * SCALE)
        for start in range(top + radius * SCALE, bottom - radius * SCALE, dash_len + gap):
            draw.line([(left, start), (left, min(start + dash_len, bottom - radius * SCALE))],
                      fill="#" + COLORS[stroke], width=width * SCALE)
            draw.line([(right, start), (right, min(start + dash_len, bottom - radius * SCALE))],
                      fill="#" + COLORS[stroke], width=width * SCALE)
    else:
        draw.rounded_rectangle(bounds, radius=radius * SCALE,
                               fill="#" + COLORS[fill], outline="#" + COLORS[stroke],
                               width=max(1, width * SCALE))
    return shape


def line(points, color="blue", width=2, dashed=False, arrow=True):
    for index, (start, end) in enumerate(zip(points, points[1:])):
        connector = slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT,
            Inches(start[0] / 100), Inches(start[1] / 100),
            Inches(end[0] / 100), Inches(end[1] / 100),
        )
        connector.line.color.rgb = rgb(color)
        connector.line.width = Pt(width * .72)
        line_xml = connector.line._get_or_add_ln()
        if dashed:
            dash = OxmlElement("a:prstDash")
            dash.set("val", "dash")
            line_xml.append(dash)
        if arrow and index == len(points) - 2:
            end_arrow = OxmlElement("a:tailEnd")
            end_arrow.set("type", "triangle")
            end_arrow.set("w", "sm")
            end_arrow.set("len", "sm")
            line_xml.append(end_arrow)

        length = math.dist(start, end)
        if dashed and length:
            for step in range(0, math.ceil(length), 12):
                p1 = tuple(start[k] + (end[k] - start[k]) * min(step / length, 1) for k in range(2))
                p2 = tuple(start[k] + (end[k] - start[k]) * min((step + 7) / length, 1) for k in range(2))
                draw.line([(p1[0] * SCALE, p1[1] * SCALE),
                           (p2[0] * SCALE, p2[1] * SCALE)],
                          fill="#" + COLORS[color], width=width * SCALE)
        else:
            draw.line([(start[0] * SCALE, start[1] * SCALE),
                       (end[0] * SCALE, end[1] * SCALE)],
                      fill="#" + COLORS[color], width=width * SCALE)
    if arrow:
        start, end = points[-2], points[-1]
        theta = math.atan2(end[1] - start[1], end[0] - start[0])
        left = (end[0] - 10 * math.cos(theta) + 5 * math.sin(theta),
                end[1] - 10 * math.sin(theta) - 5 * math.cos(theta))
        right = (end[0] - 10 * math.cos(theta) - 5 * math.sin(theta),
                 end[1] - 10 * math.sin(theta) + 5 * math.cos(theta))
        draw.polygon([(end[0] * SCALE, end[1] * SCALE),
                      (left[0] * SCALE, left[1] * SCALE),
                      (right[0] * SCALE, right[1] * SCALE)], fill="#" + COLORS[color])


def circle(cx, cy, radius, fill="white", stroke="line", width=1):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches((cx - radius) / 100),
                                   Inches((cy - radius) / 100), Inches(2 * radius / 100),
                                   Inches(2 * radius / 100))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(stroke)
    shape.line.width = Pt(width * .72)
    draw.ellipse(((cx - radius) * SCALE, (cy - radius) * SCALE,
                  (cx + radius) * SCALE, (cy + radius) * SCALE),
                 fill="#" + COLORS[fill], outline="#" + COLORS[stroke], width=width * SCALE)
    return shape


def stage_label(y, number, title):
    text(20, y, 118, 34, f"Stage {number}", 27, "ink", True)
    text(140, y + 3, 800, 30, title, 21, "ink", False)


def camera_view(x, y, w, h, label, accent="blue"):
    rect(x, y, w, h, "gray_soft", "border", 8, 1)
    # Table.
    rect(x + 12, y + h * .54, w - 24, h * .25, "white", "line", 3, 1)
    # Left and right robot arms as editable line segments.
    line([(x + 12, y + 18), (x + 33, y + 34), (x + 49, y + 57)], "border", 4, False, False)
    line([(x + w - 12, y + 18), (x + w - 33, y + 34), (x + w - 49, y + 57)], "border", 4, False, False)
    circle(x + 33, y + 34, 5, accent, accent, 1)
    circle(x + w - 33, y + 34, 5, accent, accent, 1)
    rect(x + w * .42, y + h * .59, w * .16, h * .09, "blue_soft", accent, 2, 1)
    text(x - 5, y + h + 4, w + 10, 21, label, 13, "ink", False, "center")


def token_grid(x, y, cols=5, rows=3, cell=13, gap=4, label=None, accent="border"):
    pad = 8
    grid_w = cols * cell + (cols - 1) * gap
    grid_h = rows * cell + (rows - 1) * gap
    rect(x, y, grid_w + pad * 2, grid_h + pad * 2, "white", accent, 7, 1)
    index = 0
    for row in range(rows):
        for col in range(cols):
            color = TOKEN_COLORS[index % len(TOKEN_COLORS)]
            rect(x + pad + col * (cell + gap), y + pad + row * (cell + gap),
                 cell, cell, color, color, 0, 0)
            index += 1
    if label:
        text(x - 25, y - 24, grid_w + pad * 2 + 50, 20, label, 14, "ink", False, "center")
    return grid_w + pad * 2, grid_h + pad * 2


def token_row(x, y, count=5, cell=22, gap=7, fill="purple", label=None, dashed=False):
    if label:
        text(x - 10, y - 26, count * (cell + gap) + 50, 20, label, 14, fill, False, "center")
    for index in range(count):
        rect(x + index * (cell + gap), y, cell, cell, "white" if dashed else fill,
             fill, 4, 2, dashed)
    for index in range(3):
        circle(x + count * (cell + gap) + index * 9, y + cell / 2, 2, fill, fill, 0)


def module(x, y, w, h, title, body="", fill="white", stroke="line",
           title_color="ink", title_size=18, body_size=14):
    rect(x, y, w, h, fill, stroke, 10, 1)
    text(x + 10, y + 12, w - 20, 28, title, title_size, title_color, True, "center")
    if body:
        text(x + 12, y + 50, w - 24, h - 58, body, body_size, "muted", False, "center")


def transformer_stack(x, y, w, h):
    rect(x, y, w, h, "green_soft", "green", 12, 2)
    text(x + 8, y + 12, w - 16, 28, "Action Expert", 18, "ink", True, "center")
    text(x + 8, y + 40, w - 16, 22, "Flow / L1 Head", 12, "muted", False, "center")
    block_y = y + 70
    labels = ["Self-Attn.", "Cross-Attn.", "Self-Attn.", "Cross-Attn."]
    for index, label in enumerate(labels):
        rect(x + 15, block_y + index * 30, w - 30, 23, "white", "green", 4, 1)
        text(x + 18, block_y + index * 30 + 3, w - 36, 17, label, 12, "muted", False, "center")
    text(x + 20, block_y + 121, w - 40, 18, "⋮", 17, "green", True, "center")


# Title
text(0, 8, W, 38, "AcrossWAM2.0", 31, "ink", True, "center")

# Stage boundaries and labels
rect(6, 50, 1588, 350, "bg", "border", 17, 1, True)
stage_label(61, "1", "Residual World Representation Learning")
rect(6, 418, 1588, 474, "bg", "border", 17, 1, True)
stage_label(429, "2", "Cross-VLM Policy Learning & Inference")

# ---------------- Stage 1 ----------------
camera_view(35, 115, 105, 72, "Current  o[t]")
camera_view(35, 254, 105, 72, "Real Future  o[t+h]")
module(181, 112, 132, 218, "Frozen  E", "Feature Encoder\nsame feature space", "blue_soft", "blue2", "ink", 18, 12)
text(275, 124, 24, 24, "❄", 20, "blue2", False, "center", check=False)
line([(140, 151), (181, 151)], "blue", 2, False, True)
line([(140, 290), (181, 290)], "blue", 2, False, True)
token_grid(350, 108, label="Current Feature  z[t]", accent="border")
token_grid(350, 246, label="Future Feature  z[t+h]", accent="border")
line([(313, 151), (350, 151)], "blue", 2, False, True)
line([(313, 290), (350, 290)], "blue", 2, False, True)

module(514, 236, 200, 78, "Residual Target", "Δz_gt = z[t+h] - z[t]", "gray_soft", "gray", "ink", 17, 13)
line([(437, 151), (472, 151), (472, 256), (514, 256)], "blue", 2, False, True)
line([(437, 290), (514, 290)], "blue", 2, False, True)

module(514, 108, 205, 82, "PolicyContext  C[t]", "from VLM family adapter", "blue_soft", "blue2", "ink", 17, 13)
token_row(751, 124, 5, 20, 6, "teal", "Horizon Queries  q[h]")
module(936, 104, 242, 118, "Residual World Transformer", "4–6 layers · D=512\nΔz_pred[h] = F(C[t], q[h])", "teal_soft", "teal", "ink", 17, 14)
line([(719, 149), (936, 149)], "teal", 2, False, True)
line([(890, 149), (936, 149)], "teal", 2, False, True)

token_grid(1236, 121, cols=4, rows=3, cell=14, gap=4,
           label="Pred. Residual  Δz", accent="teal")
circle(1357, 158, 18, "white", "border", 1)
text(1344, 143, 26, 28, "+", 22, "ink", True, "center")
token_grid(1419, 121, cols=4, rows=3, cell=14, gap=4,
           label="Latent Subgoal  z_hat", accent="orange")
line([(1178, 158), (1236, 158)], "teal", 2, False, True)
line([(1310, 158), (1339, 158)], "teal", 2, False, True)
line([(1375, 158), (1419, 158)], "orange", 2, False, True)
line([(437, 151), (459, 151), (459, 86), (1357, 86), (1357, 140)], "blue", 2, False, True)

module(750, 258, 308, 82, "VAM2.0 Teacher  (optional)",
       "generated future → same E → Δz_vam", "purple_soft", "purple", "purple", 16, 13)
module(1110, 258, 160, 76, "Feature Loss", "L_gt + λ_vam L_vam",
       "white", "purple", "purple", 15, 12)
line([(714, 250), (1082, 250), (1082, 278), (1110, 278)], "purple", 2, True, True)
line([(1058, 311), (1110, 311)], "purple", 2, True, True)
line([(1270, 296), (1291, 296), (1291, 207), (1273, 207), (1273, 195)],
     "purple", 2, True, True)
text(1258, 337, 290, 22, "Teacher-free at deployment", 13, "muted", False, "right")

# Stage connection: initialize/fine-tune the same student.
line([(1071, 222), (1071, 472), (1034, 472), (1034, 516)], "teal", 2, True, True)
text(1086, 385, 220, 20, "initialize / joint fine-tune", 13, "teal")

# ---------------- Stage 2 ----------------
# Inputs
camera_view(43, 773, 94, 63, "Main View")
rect(167, 773, 165, 63, "green_soft", "green", 10, 1)
text(179, 781, 141, 20, "Instruction", 15, "ink", True, "center")
text(179, 808, 141, 18, '“fold the towel”', 13, "muted", False, "center")
camera_view(369, 773, 80, 63, "Wrist View")
camera_view(464, 773, 80, 63, "Other View")

# Backbone bar
rect(38, 637, 786, 120, "navy", "navy", 15, 1)
text(61, 655, 330, 28, "Pluggable Vision-Language Backbone", 19, "white", False)
text(61, 686, 330, 23, "Qwen3.5-0.8B  /  second VLM family", 14, "white", False)
text(61, 716, 330, 20, "Family Adapter → PolicyContext  C[t]", 14, "white", False)
rect(408, 651, 390, 91, "blue", "purple", 10, 1)
token_row(433, 694, 5, 21, 7, "purple", "ACT / Context Queries")
token_row(630, 694, 5, 21, 7, "teal", "World / Horizon Queries")

line([(90, 773), (90, 757)], "blue", 2, False, True)
line([(249, 783), (249, 757)], "blue", 2, False, True)
line([(409, 773), (409, 757)], "blue", 2, False, True)
line([(504, 773), (504, 757)], "blue", 2, False, True)

# World branch and residual tokens
module(896, 516, 276, 118, "Residual World Transformer", "C[t] + q[h]\nstudent prediction only", "teal_soft", "teal", "ink", 17, 14)
line([(704, 651), (704, 600), (896, 600)], "teal", 2, False, True)
token_grid(1204, 540, cols=4, rows=3, cell=13, gap=4,
           label="World Tokens  Δz", accent="teal")
line([(1172, 575), (1204, 575)], "teal", 2, False, True)

# Gated fusion
module(1311, 523, 116, 104, "Gated Fusion", "world gate\n+ context", "orange_soft", "orange", "ink", 15, 12)
line([(1274, 575), (1311, 575)], "teal", 2, False, True)
line([(824, 683), (1291, 683), (1291, 604), (1311, 604)], "blue", 2, False, True)
text(1020, 689, 228, 19, "context bypass · gate = 0", 12, "blue", False, "center")

# Action expert and output
transformer_stack(1450, 518, 125, 224)
line([(1427, 575), (1450, 575)], "green", 2, False, True)
token_row(1430, 474, 5, 19, 6, "green", "Action Chunk  a[t:t+L]")
line([(1512, 518), (1512, 501)], "green", 2, False, True)

# Noise/state inputs to action expert.
rect(1458, 769, 108, 45, "gray_soft", "gray", 8, 1)
for row in range(2):
    for col in range(6):
        circle(1470 + col * 16, 782 + row * 16, 2.4, "gray", "gray", 0)
text(1436, 819, 150, 20, "Gaussian Noise", 12, "ink", False, "center")
line([(1512, 769), (1512, 742)], "green", 2, False, True)
rect(1302, 769, 112, 45, "gray_soft", "gray", 8, 1)
text(1311, 778, 94, 20, "Robot State", 13, "ink", False, "center")
line([(1358, 769), (1358, 714), (1450, 714)], "blue", 2, False, True)

# Loss and deployment note
rect(754, 792, 442, 55, "white", "purple", 9, 1, True)
text(770, 805, 410, 28,
     "L = L_action + λ_gt L_residual + λ_vam L_distill", 18, "ink", False, "center")
text(602, 862, 385, 18, "≤1.20B target · VAM2.0 not loaded online", 12, "muted", False, "center")

slide.notes_slide.notes_text_frame.text = (
    "AcrossWAM2.0 架构讨论稿。Stage 1 用真实未来构造主要残差目标，可选接入 VAM2.0 生成未来作为蒸馏源。"
    "真实未来、VAM2.0 未来和当前观测必须通过同一冻结视觉编码器 E，并按同一目标时间、视角和 token slot 对齐。"
    "Stage 2 部署时只使用当前/短历史观测、指令、可选机器人状态、PolicyContext、学生残差世界模型和动作专家，"
    "不加载 VAM2.0，也不输入真实未来。context bypass 和 world gate=0 用于无世界对照及故障回退。"
    "直接未来预测与残差预测需保持跨度、容量、数据和训练量相同；残差收益、≤1.20B 和成功率提升均待闭环验证。"
)

prs.save(PPTX_PATH)
preview.save(PNG_PATH)

loaded = Presentation(PPTX_PATH)
assert len(loaded.slides) == 1
assert not any(shape.shape_type == 13 for shape in loaded.slides[0].shapes)
assert not overflow, json.dumps(overflow, ensure_ascii=False, indent=2)

validation = {
    "slides": 1,
    "native_editable_shapes": len(loaded.slides[0].shapes),
    "flattened_slide_images": 0,
    "text_overflow_checks": overflow,
    "preview_resolution": [W * SCALE, H * SCALE],
    "style_reference": "user-provided acrossWAM_pipeline.png; layout language only",
    "office_native_render_checked": False,
    "gpu_used": False,
}
VALIDATION_PATH.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
print(PPTX_PATH)
print(PNG_PATH)
print(json.dumps(validation, ensure_ascii=False))
