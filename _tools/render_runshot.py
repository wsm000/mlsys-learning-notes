#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通用 runshot 渲染器：把**真实运行日志**渲染成终端风格 PNG（不做任何数据加工）。

设计原则（与 Team 约定一致）：
- 只渲染日志原文，不重写数字；表格/结论请写在日志里（脚本 print）再渲染。
- 颜色只做语义高亮（错误红 / 警告黄 / 指标绿 / 命令青），不改变文本。
- 截图必须能追溯到 taskN-evidence/ 下的原始日志文件；建议 --log 传入原始文件并保留 --footer 说明。

用法：
  python render_runshot.py --title "Mini-SGLang Task6 · CUDA Graph 扫批 (vm-60)" \
      --log ~/task6-evidence/e3-graph0.log --log ~/task6-evidence/e3-graph32.log \
      --tail 60 --out task6-evidence/figures/runshot_task6_01_graph_sweep.png

  # 或作为库：
  from render_runshot import render, read_lines
  render([("text", (200,200,200))], "out.png", "title")

在 Windows 上建议用带 Pillow 的解释器：
  .venv-task3\Scripts\python.exe _tools\render_runshot.py ...
"""
from __future__ import annotations

import argparse
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
FONT_MONO_B = "C:/Windows/Fonts/consolab.ttf"
FONT_CJK = "C:/Windows/Fonts/msyh.ttc"

BG = (12, 12, 12)
TITLE_BG = (30, 30, 30)
FG = (204, 204, 204)
GREEN = (106, 153, 85)
YELLOW = (229, 192, 123)
CYAN = (97, 175, 239)
RED = (224, 108, 117)
GRAY = (150, 150, 150)
PURPLE = (198, 120, 221)

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ERR_RE = re.compile(r"(Traceback|Error|ERROR|FAIL|OOM|out of memory|Exception|assert)", re.I)
WARN_RE = re.compile(r"(WARN|WARNING|slow|timeout|fallback|degrad)", re.I)
METRIC_RE = re.compile(
    r"(TTFT|TPOT|tok/s|tokens/s|throughput|median|p50|p99|ms\b|latency|hit rate|命中率|并发|"
    r"mem|GiB|MiB|graph|bs=)", re.I)
CMD_RE = re.compile(r"^(\s*)(vm-60:|\$ |>>> |\[CMD\]|\[RUN\])")


def _font(size: int, bold: bool = False, cjk: bool = False):
    path = FONT_CJK if cjk else (FONT_MONO_B if bold else FONT_MONO)
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def classify(text: str, color=None):
    """未显式给颜色时按语义猜一个（只影响颜色，不改文本）。"""
    if color is not None:
        return color
    if ERR_RE.search(text):
        return RED
    if WARN_RE.search(text):
        return YELLOW
    if CMD_RE.match(text):
        return CYAN
    if METRIC_RE.search(text):
        return GREEN
    if text.strip().startswith("#") or text.strip().startswith("=="):
        return PURPLE
    return FG


def render(lines, out_path, title, width=1400, font_size=17, line_h=26, pad=18,
           subtitle=None, footer=None, wrap=None, truncate=None):
    """lines: str 或 [(text, color)]。wrap: 每行最大字符数（超出换行）；truncate: 超出截断。"""
    norm = []
    for ln in lines:
        text, color = (ln if isinstance(ln, tuple) else (ln, None))
        text = ANSI.sub("", str(text)).rstrip()
        if truncate and len(text) > truncate:
            text = text[: truncate - 1] + "\u2026"
        if wrap and len(text) > wrap:
            cur = ""
            for ch in text:
                cur += ch
                if len(cur) >= wrap:
                    norm.append((cur, classify(cur, color)))
                    cur = ""
            if cur:
                norm.append((cur, classify(cur, color)))
        else:
            norm.append((text, classify(text, color)))

    head = 38 + (24 if subtitle else 0)
    body_h = line_h * max(1, len(norm))
    foot = 26 if footer else 0
    height = head + pad * 2 + body_h + foot + 8
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, width, head], fill=TITLE_BG)
    d.text((pad, 8), title, font=_font(font_size, bold=True, cjk=_has_cjk(title)),
           fill=(238, 238, 238))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([width - 24 - i * 22, 14, width - 12 - i * 22, 26], fill=c)
    if subtitle:
        d.text((pad, 40), subtitle, font=_font(font_size - 3, cjk=_has_cjk(subtitle)), fill=GRAY)

    y = head + pad
    for text, color in norm:
        f = _font(font_size, cjk=_has_cjk(text))
        d.text((pad, y), text, font=f, fill=color)
        y += line_h

    if footer:
        d.text((pad, height - foot + 2), footer,
               font=_font(font_size - 4, cjk=_has_cjk(footer)), fill=GRAY)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    print("[write]", out_path, img.size)
    return out_path


def read_lines(path, tail=None, skip_blank_runs=True):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ANSI.sub("", ln).rstrip("\n").rstrip() for ln in f]
    if tail:
        lines = lines[-tail:]
    if skip_blank_runs:
        out, prev_blank = [], False
        for ln in lines:
            blank = not ln.strip()
            if blank and prev_blank:
                continue
            out.append(ln)
            prev_blank = blank
        lines = out
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="render runshot PNG from real logs")
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", action="append", default=[], help="可多次传入；按顺序拼接")
    ap.add_argument("--text", action="append", default=[], help="额外文本行（可多次）")
    ap.add_argument("--tail", type=int, default=None, help="每个日志只取末 N 行")
    ap.add_argument("--head", type=int, default=None, help="每个日志只取前 N 行")
    ap.add_argument("--max-lines", type=int, default=None, help="整体最多渲染行数（超出取末尾）")
    ap.add_argument("--wrap", type=int, default=150)
    ap.add_argument("--subtitle", default=None)
    ap.add_argument("--footer", default=None)
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--font-size", type=int, default=17)
    args = ap.parse_args(argv)

    lines = []
    for path in args.log:
        lines.append(("vm-60:~$ cat %s" % os.path.basename(path), CYAN))
        body = read_lines(path, tail=args.tail)
        if args.head:
            body = body[: args.head]
        lines.extend(body)
        lines.append(("", FG))
    lines.extend(args.text)
    if args.max_lines and len(lines) > args.max_lines:
        lines = lines[-args.max_lines:]
    render(lines, args.out, args.title, width=args.width, font_size=args.font_size,
           subtitle=args.subtitle, footer=args.footer, wrap=args.wrap)


if __name__ == "__main__":
    main()
