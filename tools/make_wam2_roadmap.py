#!/usr/bin/env python3
"""Editable PPTX + PNG previews from one vector scene; no GPU or model loading.

Requires python-pptx, Pillow, PyMuPDF (CJK font fallback only).
Optional local dependencies: ../figure_tools/.deps.
"""
from pathlib import Path
import sys
import math
import json

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT.parent / "figure_tools" / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
import fitz

OUT = ROOT / "docs" / "figures" / "wam2_roadmap_v1"
OUT.mkdir(parents=True, exist_ok=True)
FONTBUF = fitz.Font("cjk").buffer
import io

BG = "F6F8FC"
INK = "122541"
MUTED = "5D6D83"
BLUE = "285ACB"
TEAL = "087F83"
PURPLE = "7751B8"
ORANGE = "B76B16"
LINE = "D9E1ED"
WHITE = "FFFFFF"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(16), Inches(9)
prs.core_properties.title = "AcrossWAM2.0 首版技术路线"
prs.core_properties.subject = "StarVLA 自研策略 / 残差未来特征 / VAM2 接口"
prs.core_properties.author = "KEVEONz"
prs.core_properties.keywords = "方案草案, 非已实现架构, 2026-09-09"


def rgb(s):
    return RGBColor.from_string(s)


class Scene:
    def __init__(self, num, title, subtitle):
        self.num = num
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])
        self.slide.background.fill.solid()
        self.slide.background.fill.fore_color.rgb = rgb(BG)
        self.im = Image.new("RGB", (3200, 1800), "#" + BG)
        self.draw = ImageDraw.Draw(self.im)
        self.checks = []
        self.rect(50, 46, 8, 65, TEAL, TEAL, 0)
        self.text(78, 43, 1460, 62, title, 43, INK, True)
        self.text(80, 116, 1450, 40, subtitle, 22, MUTED)
        self.line([(50, 844), (1550, 844)], LINE, arrow=False)
        self.text(50, 855, 1150, 28, "AcrossWAM2.0  /  技术讨论稿 v0.1  /  2026.09.09  /  目标与收益均待验证", 16, MUTED)
        self.text(1430, 850, 120, 35, f"0{num} / 04", 21, MUTED, align="right")

    def rect(self, x, y, w, h, fill=WHITE, stroke=LINE, radius=14, dashed=False):
        s = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                       Inches(x/100), Inches(y/100), Inches(w/100), Inches(h/100))
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
        s.line.color.rgb = rgb(stroke)
        s.line.width = Pt(0.9)
        if radius:
            s.adjustments[0] = min(0.2, radius/min(w, h))
        self.draw.rounded_rectangle((x*2, y*2, (x+w)*2, (y+h)*2), radius=radius*2,
                                    fill="#"+fill, outline="#"+stroke, width=2)
        return s

    def text(self, x, y, w, h, value, size=24, color=INK, bold=False, align="left"):
        # Explicit line breaks and a single shared font metric keep the two outputs aligned.
        font = ImageFont.truetype(io.BytesIO(FONTBUF), round(size*2))
        lines = value.split("\n")
        step = size*1.30
        maxwidth = max(self.draw.textlength(t, font=font)/2 for t in lines)
        if maxwidth > w + 2 or len(lines)*step > h+5:
            self.checks.append({"text": value, "width": round(maxwidth, 2), "box": [w, h], "font": size})
        box = self.slide.shapes.add_textbox(Inches(x/100), Inches(y/100), Inches(w/100), Inches(h/100))
        tf = box.text_frame
        tf.clear()
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        for i, t in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = Pt(step*.72)
            r = p.add_run()
            r.text = t
            r.font.name = "Microsoft YaHei"
            r.font.size = Pt(size*.72)
            r.font.bold = bold
            r.font.color.rgb = rgb(color)
            east = OxmlElement("a:ea")
            east.set("typeface", "Microsoft YaHei")
            r._r.get_or_add_rPr().append(east)
            tx = x if align == "left" else x + (w-self.draw.textlength(t, font=font)/2)/(2 if align == "center" else 1)
            self.draw.text((round(tx*2), round((y+i*step)*2)), t, font=font, fill="#"+color,
                           anchor="lt", stroke_width=1 if bold else 0)
        return box

    def line(self, pts, color=BLUE, width=2.2, dashed=False, arrow=True):
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            s = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                Inches(a[0]/100), Inches(a[1]/100), Inches(b[0]/100), Inches(b[1]/100))
            s.line.color.rgb = rgb(color)
            s.line.width = Pt(width*.72)
            ln = s.line._get_or_add_ln()
            if dashed:
                e = OxmlElement("a:prstDash"); e.set("val", "dash"); ln.append(e)
            if arrow and i == len(pts)-2:
                e = OxmlElement("a:tailEnd"); e.set("type", "triangle"); ln.append(e)
            length = math.dist(a, b)
            if dashed and length:
                for pos in range(0, math.ceil(length), 13):
                    p1 = tuple((a[k]+(b[k]-a[k])*min(pos/length,1))*2 for k in range(2))
                    p2 = tuple((a[k]+(b[k]-a[k])*min((pos+7)/length,1))*2 for k in range(2))
                    self.draw.line([p1,p2], fill="#"+color, width=round(width*2))
            else:
                self.draw.line([(a[0]*2,a[1]*2),(b[0]*2,b[1]*2)], fill="#"+color, width=round(width*2))
        if arrow:
            a,b=pts[-2:]; theta=math.atan2(b[1]-a[1],b[0]-a[0])
            tri=[b]+[(b[0]-12*math.cos(theta)+k*5*math.sin(theta),b[1]-12*math.sin(theta)-k*5*math.cos(theta)) for k in [-1,1]]
            self.draw.polygon([(p[0]*2,p[1]*2) for p in tri], fill="#"+color)

    def tag(self, x, y, w, value, color=TEAL):
        self.rect(x,y,w,38,color,color,10)
        self.text(x+8,y+6,w-16,30,value,19,WHITE,True,"center")

    def card(self,x,y,w,h,title,body,color=BLUE,fill=WHITE,ts=27,bs=22):
        self.rect(x,y,w,h,fill,LINE)
        self.rect(x,y,5,h,color,color,0)
        self.text(x+20,y+18,w-36,44,title,ts,color,True)
        if body:
            self.text(x+20,y+72,w-36,h-78,body,bs,INK)

    def save(self, name, notes):
        self.slide.notes_slide.notes_text_frame.text = notes
        self.im.save(OUT / f"{name}.png")
        return self.im


scenes=[]
s=Scene(1,"AcrossWAM2.0｜轻量、跨 VLM 的预测式控制底座",
        "首版主线：StarVLA 基础设施 + 自研策略模块；先用真实未来监督，再接入 VAM2.0 教师")
scenes.append(s)
s.tag(50,175,205,"部署预算 ≤1.20B")
s.tag(270,175,255,"训练资源 4 × A800 80G",BLUE)
s.tag(540,175,205,"残差收益待消融",ORANGE)
s.text(1020,182,530,30,"实线：部署数据流   虚线：训练监督",18,MUTED,align="right")
s.rect(50,235,1500,345,"EEF3FC",LINE,18)
s.text(74,250,400,35,"01  高频策略 / 不加载视频教师",22,BLUE,True)
s.card(75,315,185,178,"观测与指令","当前 / 短历史\n多相机 RGB\n原始任务文本",ts=25,bs=21)
s.card(300,315,220,178,"轻量 VLM","Qwen3.5-0.8B\nFamily Adapter\n第二家族待验证",ts=25,bs=21)
s.card(560,315,220,178,"统一上下文","PolicyContext\n64 tokens × 512\n时间 / 视角 mask",ts=25,bs=21)
s.card(825,298,285,138,"未来残差预测器","Δz_pred = F(C, h)\n4–6 层 / D=512 / S=1",TEAL,ts=25,bs=21)
s.card(1170,315,350,178,"轻量动作专家 → 动作块","上下文 + 预测 Δz_pred + 可选状态\n门控融合 / world gate=0 对照\n4-step Flow 对照并行 L1",BLUE,ts=25,bs=20)
for a,b in [(260,300),(520,560),(780,825)]:
    s.line([(a,375),(b,375)])
s.line([(1110,367),(1170,367)],TEAL)
s.line([(670,493),(670,542),(1280,542),(1280,493)],BLUE)
s.text(795,514,385,27,"上下文直连：不强迫依赖未来预测",17,BLUE)
s.text(830,451,280,62,"h 使用物理时间；多跨度\n作为独立后续实验",19,MUTED)
s.rect(50,610,1500,172,"F1ECF8",LINE,18)
s.text(74,623,460,33,"02  仅训练期 / 不进入首版部署预算",22,PURPLE,True)
s.card(75,675,320,83,"真实未来 / VAM2 生成未来","",PURPLE,ts=20)
s.card(445,675,325,83,"同一冻结编码器 E → Δz 目标","",PURPLE,ts=20)
s.card(820,675,290,83,"真实监督 + 可选教师蒸馏","",PURPLE,ts=20)
s.line([(395,716),(445,716)],PURPLE,dashed=True)
s.line([(770,716),(820,716)],PURPLE,dashed=True)
s.line([(970,675),(970,590),(1135,590),(1135,280),(970,280),(970,298)],PURPLE,dashed=True)
s.text(1150,668,360,85,"首版动作训练始终使用学生预测\n真实未来只做标签，不作输入\nVAM2.0：待真实模型接入验收",19,PURPLE)
s.text(50,800,1480,32,"自研范围：策略接口、未来预测、动作融合与训练目标；复用预训练权重及 StarVLA 数据 / 训练 / 评测设施。",19,MUTED)
s.save("01_architecture","方案草案，非已实现系统。动作头接收预测残差；冻结编码器 E 用于离线当前/未来监督，不要求额外视觉教师部署。参数预算需完整计入视觉塔、词嵌入等。预测时间跨度可配置，首轮直接/残差对比固定同一跨度。VAM2 教师仅在交付、验证后加入。来源：docs/acrosswam2_rebuild_research_20260909.md 及本次残差讨论。")

s=Scene(2,"残差预测｜学习未来变化，而不是复制完整场景",
        "候选机制而非效果结论：固定锚点下，残差 MSE 与重建未来 MSE 等价；需要公平消融验证收益")
scenes.append(s)
s.tag(50,181,255,"学生预测：训练 / 推理共用",TEAL)
s.card(60,246,300,150,"统一策略上下文 C","观测 + 指令 + 时间查询 h\n不输入真实未来",BLUE,ts=26,bs=22)
s.card(430,246,335,150,"轻量残差预测器 Fθ","输出预测变化 Δz_pred\n保留 camera / time / slot",TEAL,ts=26,bs=22)
s.card(845,246,325,150,"门控动作融合","C + Δz_pred + 状态 mask\n预测动作块 a[t:t+L]",BLUE,ts=26,bs=22)
s.card(1240,246,300,150,"动作监督","示范动作 → L_action\n闭环成功率决定取舍",BLUE,ts=26,bs=21)
s.line([(360,320),(430,320)])
s.line([(765,320),(845,320)],TEAL)
s.line([(1170,320),(1240,320)])
s.tag(50,444,255,"目标构造：只在训练期存在",PURPLE)
s.card(60,507,300,185,"当前 / 真实未来","z_now = E(o_now)\nz_next = E(o_next)\nΔz_gt = z_next - z_now",PURPLE,ts=26,bs=22)
s.card(430,507,335,185,"VAM2 生成未来（后接）","相同上下文与指令 → 视频\nΔz_vam = E(video) - z_now\n同一冻结 E / 同一时间与视角",PURPLE,ts=23,bs=21)
s.card(845,507,325,185,"残差监督 / 教师蒸馏","L_gt：预测 Δz_pred 对齐 Δz_gt\nL_vam：可选教师残差目标\n真实轨迹优先；权重由验证集选",PURPLE,ts=25,bs=20)
s.line([(360,600),(390,600),(390,710),(800,710),(800,620),(845,620)],PURPLE,dashed=True)
s.line([(765,563),(845,563)],PURPLE,dashed=True)
s.line([(1005,507),(1005,451),(600,451),(600,396)],PURPLE,dashed=True)
s.card(1240,507,300,185,"必须守住的边界","E 冻结，目标停止梯度\nGT 不直接喂给动作头\n原生 DiT 特征需单独对齐\n动作残差修正暂不叠加",ORANGE,ts=25,bs=20)
s.rect(60,738,1480,79,"E8F4F2","CBE2DE")
s.text(82,752,1450,48,"总目标：L_action + λ_gt L_gt + λ_vam L_vam       首轮 λ_vam = 0；VAM2 教师有效后才启用",25,TEAL,True)
s.save("02_residual_learning","公式为候选目标。L_gt = ||Δz_hat - (E(real_future)-E(current))||²。固定 E 与锚点时等价于未来重建 MSE，不能声称损失天然聚焦运动。可重建 z_hat_future = z_current + Δz_hat 作为监督/诊断，但首版动作直接使用预测残差，E 不强制部署。VAM2 多模态未来不应与 GT 强行平均；首版 S=1、小权重、验证集选择。旧 pred_target_attention 实验将直接一步预测和残差长跨度预测比较，无法支持纯残差因果结论。")

s=Scene(3,"VAM2.0 × WAM2.0｜先冻结协议，再验收真实能力",
        "VAM2.0 负责通用视频生成；WAM2.0 负责状态、动作与任务闭环。形状适配不等于语义兼容。")
scenes.append(s)
s.card(60,210,390,372,"AcrossVAM2.0 / 视频教师","通用 Video DiT\n文本 / 图像 / 参考帧 → 视频\nAMST：可选训练辅助监督\n\n不承担机器人动作控制\n不强制输入 state / action\n不负责 success / task evaluator",PURPLE,ts=26,bs=23)
s.card(520,210,565,372,"版本化 WorldProvider 协议","请求：原始文本 + RGB + 时间戳 + camera ID\n身份：episode / context / text / 权重哈希\n输出：类型声明 + 特征 / 视频 + valid mask\n轴规范：[B, S, V, K, N, D]\n语义：clean_future ≠ velocity ≠ dit_feature\n扩展：native latent / AMST 均为可选\n运行：能力协商、reset、超时与缓存失效",TEAL,ts=27,bs=21)
s.card(1155,210,385,372,"AcrossWAM2.0 / 控制底座","Family Adapter + 统一上下文\n学生世界预测 + 动作专家\n状态 / 具身配置 / 动作归一化\n\n离线：教师缓存 → 蒸馏监督\n在线：低频服务作为后续扩展\n故障：回退学生 / 无世界策略",BLUE,ts=25,bs=22)
s.line([(450,365),(520,365)],PURPLE)
s.line([(1085,365),(1155,365)],TEAL)
s.text(65,601,1480,37,"首版接入验收：三道门全部通过，才称为“兼容真实 VAM2.0”",27,INK,True)
s.card(60,657,470,150,"G1  数据语义","时间与相机分轴；缓存身份精确\n真实 / 生成视频通过同一冻结 E",TEAL,ts=25,bs=22)
s.card(560,657,470,150,"G2  模型行为","真实 checkpoint + golden samples\n上下文或指令改变时响应正确",TEAL,ts=25,bs=22)
s.card(1060,657,480,150,"G3  策略闭环","无未来泄漏；异常降级可运行\n验证成功率与延迟，而非仅看画质",TEAL,ts=25,bs=22)
s.save("03_vam2_contract","职责以用户最新定位为准，不延续附件中强制粒子瓶颈。参考帧续写、多视角与 AMST 输出须由 VAM2 团队声明实际支持能力。协议为待双方冻结的建议。B=batch,S=sample,V=view,K=future time,N=token slot,D=feature width。缓存还需时间、配置与 encoder/projector 版本。在线服务为后续可选，不计入首发学生独立部署目标；若启用需单独核算全系统成本。Fallback 需要训练和闭环验证。")

s=Scene(4,"验证路线｜先把因果关系做干净，再扩大系统能力",
        "固定数据、动作定义与评测协议；B/C 固定参数、跨度和训练步数。用闭环收益而非特征误差决定保留模块。")
scenes.append(s)
stages=[("A","无世界轻量基线","锁定 StarVLA / 复测 WAM1\n统一上下文 + 小动作头\n先验证控制底座",BLUE),
        ("B","直接未来预测","相同 h 的完整未来目标\n动作接收学生预测\n与等预算无世界策略比较",BLUE),
        ("C","未来残差预测","只改变预测参数化 / 目标\n同 h、同容量、同训练量\n检验残差的独立贡献",TEAL),
        ("D","VAM2 离线蒸馏","C + 教师监督（后接）\n真实未来监督仍保留\n无收益则不宣称教师增益",PURPLE)]
for i,(letter,title,body,col) in enumerate(stages):
    x=60+i*380
    s.tag(x,214,70,letter,col)
    s.card(x,268,345,196,title,body,col,ts=26,bs=21)
    if i<3: s.line([(x+345,355),(x+380,355)],col)
s.rect(60,493,1485,54,"FFF4E7","EFDFC9")
s.text(78,504,1450,36,"扩展顺序：多时间跨度 → 第二 VLM 家族 → token / 动作头压缩 → 可选在线 VAM2；不要同时改变多个变量。",22,ORANGE)
s.card(60,578,710,235,"成功率门禁 / Validation 选模","LIBERO + RoboTwin：同任务、同初态、同动作定义\n三训练种子；配对差值 / 置信区间 / 逐任务失败分析\ncorrect / shuffled / zero + 可执行指令反事实\n视频指标仅辅助：persistence、PSNR、SSIM、LPIPS",BLUE,ts=26,bs=22)
s.card(805,578,740,235,"轻量门禁 / 4 × A800 的执行原则","完整部署参数 ≤1.20B；p95 延迟较紧凑基线 -20%*\n0.95B VLM + 0.03B adapter + 0.06B world\n+ 0.10B action + 0.04B 其余 + 0.02B 余量\n先测 200 step 吞吐，再分配训练 / 验证 / 教师缓存",TEAL,ts=26,bs=21)
s.text(60,818,1490,24,"* 预算与延迟均为目标，非实测；第二 VLM 可重训 adapter，核心接口不改；测试集不参与 checkpoint 选择。",16,MUTED)
s.save("04_validation_roadmap","A/B/C/D 是本图局部消融命名，不覆盖调研文档 E0-E6 编号。A 与预测分支需额外做等参数加宽动作头对照；B/C 保持相同条件和 horizon，不能将单步直接预测对比长跨度残差。建议多跨度独立消融。部署 ≤1.20B 相对紧凑 1.472646976B 约减18.5%，只是预算。当前图不承诺成功率提升，必须用闭环配对统计检验。实时 validation、text dropout、断点续训和训练状态可复现应纳入实现阶段。旧训练路线保持暂停。")

path=OUT / "AcrossWAM2.0_技术路线_v0.1.pptx"
prs.save(path)
issues=[{"slide":s.num,**item} for s in scenes for item in s.checks]
# Check OOXML round trip and ensure this is not a deck made from flattened pictures.
loaded=Presentation(path)
assert len(loaded.slides)==4
assert all(not any(sh.shape_type==13 for sh in sl.shapes) for sl in loaded.slides)
assert not issues, json.dumps(issues,ensure_ascii=False,indent=2)
thumb=Image.new("RGB",(1640,960),"#E2E7F0")
for i,s in enumerate(scenes):
    im=s.im.resize((800,450),Image.Resampling.LANCZOS)
    thumb.paste(im,(10+(i%2)*820,10+(i//2)*480))
thumb.save(OUT / "00_contact_sheet.png")
report={"slides":4,"native_editable_shapes":[len(s.shapes) for s in loaded.slides],"text_overflow_checks":issues,
        "preview":"shared-scene Pillow render, not PowerPoint screenshot","resolution":"3200x1800 each","gpu_used":False}
(OUT/"validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(path)
print(json.dumps(report,ensure_ascii=False))
