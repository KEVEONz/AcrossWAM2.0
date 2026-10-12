#!/usr/bin/env python3
"""Generate a one-page, editable AcrossWAM2.0 architecture deck and PNG preview."""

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


OUT = ROOT / "docs" / "figures" / "wam2_roadmap_onepage"
OUT.mkdir(parents=True, exist_ok=True)
PPTX_PATH = OUT / "AcrossWAM2.0_整体技术路线图_v1.0.pptx"
PNG_PATH = OUT / "AcrossWAM2.0_整体技术路线图_v1.0.png"
VALIDATION_PATH = OUT / "validation.json"

W, H = 1600, 900
SCALE = 2
COLORS = {
    "bg": "F8FAFC",
    "ink": "15263F",
    "muted": "64748B",
    "line": "D8E1EC",
    "blue": "285EC7",
    "blue_soft": "EDF3FE",
    "teal": "0B8585",
    "teal_soft": "E9F7F6",
    "purple": "7850B8",
    "purple_soft": "F4EFFB",
    "orange": "BA6A14",
    "orange_soft": "FFF5E8",
    "white": "FFFFFF",
}


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


prs = Presentation()
prs.slide_width = Inches(16)
prs.slide_height = Inches(9)
prs.core_properties.title = "AcrossWAM2.0 整体技术路线图"
prs.core_properties.subject = "轻量跨 VLM 预测式控制底座"
prs.core_properties.author = "KEVEONz"
prs.core_properties.keywords = "AcrossWAM2.0, StarVLA, VAM2.0, residual world model"
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = rgb(COLORS["bg"])

image = Image.new("RGB", (W * SCALE, H * SCALE), "#" + COLORS["bg"])
draw = ImageDraw.Draw(image)
font_buffer = fitz.Font("cjk").buffer
overflow = []


def font(size: int):
    return ImageFont.truetype(io.BytesIO(font_buffer), size * SCALE)


def add_text(x, y, w, h, value, size=20, color="ink", bold=False,
             align="left", valign="top"):
    lines = value.split("\n")
    line_step = size * 1.28
    fnt = font(size)
    widths = [draw.textlength(line, font=fnt) / SCALE for line in lines]
    required_h = len(lines) * line_step
    if (widths and max(widths) > w + 3) or required_h > h + 6:
        overflow.append({"text": value, "required_width": round(max(widths), 1),
                         "box": [w, h], "font": size})

    shape = slide.shapes.add_textbox(Inches(x / 100), Inches(y / 100),
                                     Inches(w / 100), Inches(h / 100))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = False
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE}[valign]
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                               "right": PP_ALIGN.RIGHT}[align]
        paragraph.space_before = paragraph.space_after = Pt(0)
        paragraph.line_spacing = Pt(line_step * 0.72)
        run = paragraph.add_run()
        run.text = line
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(size * 0.72)
        run.font.bold = bold
        run.font.color.rgb = rgb(COLORS[color])
        east_asian = OxmlElement("a:ea")
        east_asian.set("typeface", "Microsoft YaHei")
        run._r.get_or_add_rPr().append(east_asian)

    if valign == "middle":
        base_y = y + (h - required_h) / 2
    else:
        base_y = y
    for index, line in enumerate(lines):
        line_w = widths[index]
        tx = x if align == "left" else x + (w - line_w) / 2 if align == "center" else x + w - line_w
        draw.text((tx * SCALE, (base_y + index * line_step) * SCALE), line,
                  font=fnt, fill="#" + COLORS[color], stroke_width=1 if bold else 0)
    return shape


def add_rect(x, y, w, h, fill="white", stroke="line", radius=12, width=1):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x / 100), Inches(y / 100),
                                   Inches(w / 100), Inches(h / 100))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(COLORS[fill])
    shape.line.color.rgb = rgb(COLORS[stroke])
    shape.line.width = Pt(width * 0.72)
    if radius and shape.adjustments:
        shape.adjustments[0] = min(0.16, radius / min(w, h))
    draw.rounded_rectangle((x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE),
                           radius=radius * SCALE, fill="#" + COLORS[fill],
                           outline="#" + COLORS[stroke], width=max(1, width * SCALE))
    return shape


def add_line(points, color="blue", width=2, dashed=False, arrow=True):
    for index, (start, end) in enumerate(zip(points, points[1:])):
        connector = slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT,
            Inches(start[0] / 100), Inches(start[1] / 100),
            Inches(end[0] / 100), Inches(end[1] / 100),
        )
        connector.line.color.rgb = rgb(COLORS[color])
        connector.line.width = Pt(width * 0.72)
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
            for step in range(0, math.ceil(length), 13):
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
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        tip = end
        left = (end[0] - 10 * math.cos(angle) + 5 * math.sin(angle),
                end[1] - 10 * math.sin(angle) - 5 * math.cos(angle))
        right = (end[0] - 10 * math.cos(angle) - 5 * math.sin(angle),
                 end[1] - 10 * math.sin(angle) + 5 * math.cos(angle))
        draw.polygon([(tip[0] * SCALE, tip[1] * SCALE),
                      (left[0] * SCALE, left[1] * SCALE),
                      (right[0] * SCALE, right[1] * SCALE)], fill="#" + COLORS[color])


def add_module(x, y, w, h, number, title, body, accent="blue", fill="white"):
    add_rect(x, y, w, h, fill, "line", 12, 1)
    add_rect(x, y, 5, h, accent, accent, 0, 0)
    add_text(x + 20, y + 17, 34, 29, number, 17, accent, True)
    add_text(x + 54, y + 14, w - 70, 38, title, 23, "ink", True)
    add_text(x + 20, y + 66, w - 38, h - 74, body, 16, "muted")


# Title and framing
add_rect(54, 46, 6, 66, "teal", "teal", 0, 0)
add_text(80, 44, 1050, 60, "AcrossWAM2.0｜轻量跨 VLM 的预测式控制底座", 39, "ink", True)
add_text(82, 107, 1120, 34,
         "StarVLA 基础设施  ·  自研统一策略接口 / 残差世界预测 / 动作专家  ·  VAM2.0 作为训练期教师",
         19, "muted")
add_text(1240, 55, 305, 28, "TARGET  ≤ 1.20B DEPLOY", 17, "teal", True, "right")
add_text(1240, 88, 305, 26, "TRAIN  4 × A800 80G", 16, "muted", False, "right")

# Training-only supervision branch
add_text(59, 165, 145, 24, "TRAINING ONLY", 15, "purple", True)
add_text(202, 164, 410, 25, "真实未来优先；VAM2.0 教师后接并独立验收", 16, "muted")
add_rect(59, 202, 458, 82, "purple_soft", "purple", 10, 1)
add_text(76, 216, 194, 24, "真实未来  o[t+h]", 19, "purple", True, "center")
add_text(76, 246, 194, 20, "轨迹内 · GT 优先", 14, "muted", False, "center")
add_line([(288, 211), (288, 275)], "purple", 1, False, False)
add_text(306, 216, 194, 24, "VAM2.0 生成未来", 19, "purple", True, "center")
add_text(306, 246, 194, 20, "离线缓存 · 可选蒸馏", 14, "muted", False, "center")
add_rect(585, 202, 260, 82, "white", "purple", 10, 1)
add_text(604, 215, 222, 24, "冻结视觉编码器  E", 19, "purple", True, "center")
add_text(604, 246, 222, 20, "Δz_target = E(future) - E(now)", 14, "muted", False, "center")
add_line([(517, 243), (585, 243)], "purple", 2, False, True)

# Deployment lane
add_rect(48, 325, 1504, 338, "blue_soft", "line", 18, 1)
add_text(69, 342, 224, 26, "DEPLOYMENT PATH", 16, "blue", True)
add_text(293, 341, 440, 26, "高频闭环策略 · 不加载 VAM2.0", 16, "muted")
add_module(72, 396, 190, 174, "01", "多模态输入",
           "多视角 RGB / 短历史\n原始任务指令\nstate + valid mask")
add_module(309, 396, 220, 174, "02", "可替换 VLM",
           "Qwen3.5-0.8B（首版）\nFamily Adapter\n第二家族验证")
add_module(576, 396, 222, 174, "03", "PolicyContext",
           "Resampler: 64 × 512\ntime / camera mask\nlanguage mask · 固定接口", "blue")
add_module(855, 382, 245, 202, "04", "残差世界模型",
           "Δz_pred[h] = F(C, q[h])\n4–6 layers · D=512 · S=1\n多时间跨度后续独立消融", "teal", "teal_soft")
add_module(1163, 396, 258, 174, "05", "门控动作专家",
           "C + gate · Δz_pred + state\n4-step Flow ↔ parallel L1\n输出 action chunk", "blue")
add_rect(1463, 425, 70, 116, "white", "blue", 10, 1)
add_text(1475, 443, 47, 34, "06", 16, "blue", True, "center")
add_text(1473, 480, 51, 55, "执行\n闭环", 18, "ink", True, "center")

add_line([(262, 483), (309, 483)], "blue")
add_line([(529, 483), (576, 483)], "blue")
add_line([(798, 483), (855, 483)], "teal")
add_line([(1100, 483), (1163, 483)], "teal")
add_line([(1421, 483), (1463, 483)], "blue")

# Direct bypass from context to action head.
add_line([(687, 570), (687, 635), (1292, 635), (1292, 570)], "blue", 2, False, True)
add_text(790, 638, 380, 19, "context bypass · world gate = 0", 13, "blue", False, "center")

# Teacher supervision to student; robot state direct route.
add_line([(715, 284), (715, 314), (978, 314), (978, 382)], "purple", 2, True, True)
add_text(1000, 294, 225, 22, "L_gt + λ_vam L_vam", 15, "purple")
add_line([(167, 570), (167, 606), (1140, 606), (1140, 538), (1163, 538)], "orange", 2, True, True)
add_text(967, 579, 154, 19, "state direct route", 13, "orange", False, "right")

# Research sequence
add_text(58, 700, 210, 25, "RESEARCH SEQUENCE", 15, "ink", True)
stage_x = [59, 381, 703, 1025]
stage_titles = ["A  轻量无世界基线", "B  同跨度直接未来", "C  同跨度残差未来", "D  VAM2 蒸馏 + 跨 VLM"]
stage_bodies = ["先验证控制底座", "等预算、等训练量", "只改变预测参数化", "真实教师通过后启用"]
stage_colors = ["blue", "blue", "teal", "purple"]
for index, x in enumerate(stage_x):
    add_rect(x, 742, 275, 73, "white", stage_colors[index], 9, 1)
    add_text(x + 16, 753, 244, 24, stage_titles[index], 17, stage_colors[index], True)
    add_text(x + 16, 782, 244, 18, stage_bodies[index], 14, "muted")
    if index < 3:
        add_line([(x + 275, 778), (x + 322, 778)], stage_colors[index], 2, False, True)
add_rect(1347, 742, 186, 73, "orange_soft", "orange", 9, 1)
add_text(1362, 753, 154, 24, "闭环判定", 17, "orange", True, "center")
add_text(1362, 782, 154, 18, "success · p95 · params", 13, "muted", False, "center")
add_line([(1300, 778), (1347, 778)], "purple", 2, False, True)

add_line([(54, 848), (1546, 848)], "line", 1, False, False)
add_text(55, 860, 1030, 22,
         "接口边界：VAM2.0 负责 action-free 视频 / 表征；WAM2.0 负责 state、动作、成功判定与闭环评测。",
         14, "muted")
add_text(1160, 860, 386, 22, "DESIGN HYPOTHESIS · NOT YET VALIDATED", 13, "muted", False, "right")

slide.notes_slide.notes_text_frame.text = (
    "本页为 AcrossWAM2.0 首版整体技术路线，不代表模型已经实现或获得成功率提升。"
    "部署主路径不加载 VAM2.0；真实未来和 VAM2.0 生成未来只用于训练监督。"
    "残差预测首轮需要与同时间跨度、同容量、同训练量的直接未来预测公平比较。"
    "固定锚点下残差 MSE 与未来重建 MSE 等价，因此最终以闭环成功率、参数和延迟判定。"
    "首版部署预算 ≤1.20B 和 p95 延迟下降目标均需实测。"
)

prs.save(PPTX_PATH)
image.save(PNG_PATH)

loaded = Presentation(PPTX_PATH)
assert len(loaded.slides) == 1
native_shapes = len(loaded.slides[0].shapes)
assert not any(shape.shape_type == 13 for shape in loaded.slides[0].shapes)
assert not overflow, json.dumps(overflow, ensure_ascii=False, indent=2)

validation = {
    "slides": 1,
    "native_editable_shapes": native_shapes,
    "flattened_slide_images": 0,
    "text_overflow_checks": overflow,
    "preview_resolution": [W * SCALE, H * SCALE],
    "preview_renderer": "shared coordinate scene rendered with Pillow",
    "office_native_render_checked": False,
    "gpu_used": False,
}
VALIDATION_PATH.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
print(PPTX_PATH)
print(PNG_PATH)
print(json.dumps(validation, ensure_ascii=False))
