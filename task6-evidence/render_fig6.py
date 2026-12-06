#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task6 图 6：场景 x 指标 对照图（Pillow 绘制，数据全部来自 e1-e4-batch.log 的 E4ROW 行）。

不画 mini vs SGLang 的绝对对比（SGLang 本机不可得、公开基准网络不可达），
改为 mini 自身四场景的指标形态图 + 归因报告的四维乘子示意，避免任何编造数字。
"""
from __future__ import annotations

import os
import re

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
EV = HERE
FIG = os.path.join(EV, "figures")
os.makedirs(FIG, exist_ok=True)

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
FONT_MONO_B = "C:/Windows/Fonts/consolab.ttf"
FONT_CJK = "C:/Windows/Fonts/msyh.ttc"

BG = (12, 12, 12)
PANEL = (24, 24, 24)
FG = (204, 204, 204)
GRAY = (150, 150, 150)
GREEN = (106, 153, 85)
CYAN = (97, 175, 239)
YELLOW = (229, 192, 123)
RED = (224, 108, 117)
PURPLE = (198, 120, 221)


def font(size, bold=False, cjk=False):
    path = FONT_CJK if cjk else (FONT_MONO_B if bold else FONT_MONO)
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def has_cjk(s):
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def f4(s, bold=False):
    return font(14 if not bold else 15, bold=bold, cjk=has_cjk(s))


# ---- 数据：逐字来自 task6-evidence/e1-e4-batch.log 的 E4ROW 行 ----
SCEN = [
    # name, ttft_med, ttft_p90, tpot, out_tok_s, hit_rate_pct
    ("s1_short\n8conc x 128in", 35.47, 35.67, 2.3245, 3084.60, 0.0),
    ("s2_long\n2conc x 4096in", 104.66, 130.99, 3.2732, 490.58, 0.0),
    ("s3_multiturn\n4 turns", 17.30, 18.46, 1.9830, 474.27, 67.84),
    ("s4_highconc\n32conc x 512in", 108.32, 145.07, 4.9575, 5510.96, 0.0),
]

W, H = 1500, 980
img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
d.rectangle([0, 0, W, 44], fill=(30, 30, 30))
d.text((18, 10), "Mini-SGLang Task6 · 场景 × 指标（vm-60, Qwen3-0.6B bf16, graph auto=160, radix）",
       font=font(18, bold=True, cjk=True), fill=(238, 238, 238))
for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    d.ellipse([W - 24 - i * 22, 16, W - 12 - i * 22, 28], fill=c)


def panel(x0, y0, x1, y1, title, values, labels, vmax, color, fmt="{:.2f}", unit=""):
    d.rectangle([x0, y0, x1, y1], fill=PANEL, outline=(60, 60, 60))
    d.text((x0 + 12, y0 + 10), title, font=font(15, bold=True, cjk=True), fill=FG)
    bx0, by0, bx1, by1 = x0 + 46, y0 + 42, x1 - 16, y1 - 46
    d.line([bx0, by1, bx1, by1], fill=(90, 90, 90))
    d.line([bx0, by0, bx0, by1], fill=(90, 90, 90))
    n = len(values)
    slot = (bx1 - bx0) / n
    bw = slot * 0.5
    for i, (v, lab) in enumerate(zip(values, labels)):
        h = (v / vmax) * (by1 - by0) if vmax > 0 else 0
        cx = bx0 + slot * i + (slot - bw) / 2
        d.rectangle([cx, by1 - h, cx + bw, by1], fill=color)
        d.text((cx - 8, by1 - h - 22), fmt.format(v) + unit, font=font(13), fill=color)
        for j, part in enumerate(lab.split("\n")):
            d.text((bx0 + slot * i + 2, by1 + 6 + j * 16), part, font=font(12, cjk=True), fill=GRAY)


labels = [s[0] for s in SCEN]
ttft = [s[1] for s in SCEN]
ttft90 = [s[2] for s in SCEN]
tpot = [s[3] for s in SCEN]
tps = [s[4] for s in SCEN]
hit = [s[5] for s in SCEN]

# panel 1: TTFT med + p90（双色叠画）
d.rectangle([20, 60, 740, 400], fill=PANEL, outline=(60, 60, 60))
d.text((32, 70), "TTFT（ms，中位 + p90）", font=font(15, bold=True, cjk=True), fill=FG)
bx0, by0, bx1, by1 = 66, 102, 724, 354
d.line([bx0, by1, bx1, by1], fill=(90, 90, 90)); d.line([bx0, by0, bx0, by1], fill=(90, 90, 90))
vmax = 150.0
slot = (bx1 - bx0) / len(ttft)
for i in range(len(ttft)):
    h1 = ttft[i] / vmax * (by1 - by0)
    h2 = ttft90[i] / vmax * (by1 - by0)
    cx = bx0 + slot * i + slot * 0.18
    d.rectangle([cx, by1 - h1, cx + slot * 0.26, by1], fill=CYAN)
    d.rectangle([cx + slot * 0.30, by1 - h2, cx + slot * 0.56, by1], fill=(60, 110, 160))
    d.text((cx - 10, by1 - h2 - 20), "%.1f/%.1f" % (ttft[i], ttft90[i]), font=font(12), fill=CYAN)
    for j, part in enumerate(labels[i].split("\n")):
        d.text((bx0 + slot * i + 4, by1 + 6 + j * 16), part, font=font(12, cjk=True), fill=GRAY)
d.text((bx0 + 6, by0 - 2), "刻度 0~150 ms；左柱=med，右柱=p90", font=font(12), fill=GRAY)

panel(760, 60, 1480, 400, "TPOT（ms/token，中位）", tpot, labels, 5.5, GREEN, "{:.2f}", " ms")
panel(20, 420, 740, 700, "输出吞吐（output tok/s）", tps, labels, 6000.0, PURPLE, "{:.0f}", " tok/s")
panel(760, 420, 1480, 700, "Cache Hit Rate（%，仅 s3 有共享前缀）", hit, labels, 100.0, YELLOW, "{:.2f}", "%")

# 底部：归因四维乘子（文字，全部标注实测/估算）
d.rectangle([20, 720, 1480, 940], fill=PANEL, outline=(60, 60, 60))
d.text((32, 730), "归因：decode 稳态吞吐 = 1/TPOT_GPU × ρ_launch × L_ctx × (1+k)  —— 四个乘子分别对应四种工程深度",
       font=font(15, bold=True, cjk=True), fill=FG)
rows = [
    ("② CUDA Graph（ρ_launch）", "本机实测 3.6~4.5x（表：8.61→1.93 / 9.31→2.29 / 10.80→3.01）", "实测", GREEN),
    ("① 调度（L_ctx / 有效载荷）", "overlap +4%（graph off）/+38~63%（graph on）；无 in-batch 前缀去重", "实测+估算", CYAN),
    ("④ 投机解码（1+k）", "mini 缺失；EAGLE 典型 γ=4、接受率 0.6~0.8 → 净加速 1.8~2.6x", "估算（维度缺失）", YELLOW),
    ("③ 量化（1/TPOT_GPU 分子）", "本工作点 ≈0x；容量维度 FP8 KV 约 1.6~1.9x（Task5 实测 1.94x）", "估算+Task5实测", RED),
]
y = 760
for name, desc, kind, color in rows:
    d.text((40, y), name, font=font(14, bold=True, cjk=True), fill=color)
    d.text((330, y), desc, font=font(13, cjk=True), fill=FG)
    d.text((1080, y), "[%s]" % kind, font=font(13), fill=GRAY)
    y += 30
d.text((40, y + 8),
       "SGLang 绝对数字未取到（本机装不上 + 公开基准页网络不可达，见 task6-evidence 卡点表），故本图只画 mini 实测与标注清楚的估算。",
       font=font(13, cjk=True), fill=GRAY)

img.save(os.path.join(FIG, "runshot_task6_06_scenario_metrics.png"))
print("[write]", os.path.join(FIG, "runshot_task6_06_scenario_metrics.png"), img.size)
