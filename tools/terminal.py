"""Rend un journal texte réel (proofs/*.txt) en image PNG de terminal pour les README.

Usage : python tools/terminal.py proofs/x.txt figures/x.png "titre"
"""
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import matplotlib

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
S = 2  # densité


def render(src, dst, title="", width=132):
    raw = re.sub(r"\x1b\[[0-9;]*m", "", Path(src).read_text())
    lines = []
    for line in raw.rstrip().splitlines():
        line = line.expandtabs(4)
        while len(line) > width:
            lines.append(line[:width])
            line = "    " + line[width:]
        lines.append(line)
    font = ImageFont.truetype(str(FONTS / "DejaVuSansMono.ttf"), 13 * S)
    bold = ImageFont.truetype(str(FONTS / "DejaVuSansMono-Bold.ttf"), 13 * S)
    cw, lh, pad, bar = font.getlength("M"), 19 * S, 16 * S, 34 * S
    W = int(max(max(map(len, lines)), 70) * cw + 2 * pad)
    H = bar + 2 * pad + lh * len(lines)
    im = Image.new("RGB", (W, H), "#191919")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, bar], fill="#2c2c2c")
    d.text((pad, 8 * S), title, font=font, fill="#b5b5b5")
    for i, line in enumerate(lines):
        color, f = "#e4e4e4", font
        if line.startswith("$"):
            color, f = "#6aabf1", bold
        elif re.search(r"FAIL|Error|REJET|BLOQU|\bKO\b|firing|drift detected|DÉRIVE", line):
            color = "#ff8a8a"
        elif re.search(r"PASS|passed|\bOK\b|up to date|successfully|healthy|Healthy", line):
            color = "#5fd873"
        d.text((pad, bar + pad + i * lh), line, font=f, fill=color)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)
    print("terminal :", dst)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
