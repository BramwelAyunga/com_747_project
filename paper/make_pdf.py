"""
make_pdf.py
Generate paper/code_submission.pdf containing all six pipeline scripts,
one script per page-group, with filename headers and page numbers.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Preformatted
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase.pdfmetrics import stringWidth

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OUT_PATH = os.path.join(BASE_DIR, "paper", "code_submission.pdf")

SCRIPTS = [
    os.path.join(BASE_DIR, "src", "01_load_clean.py"),
    os.path.join(BASE_DIR, "src", "02_eda.py"),
    os.path.join(BASE_DIR, "src", "03_rfm.py"),
    os.path.join(BASE_DIR, "src", "04_clustering.py"),
    os.path.join(BASE_DIR, "src", "05_churn_model.py"),
    os.path.join(BASE_DIR, "src", "06_apriori.py"),
]

# ── Page geometry ──────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4
MARGIN = 20 * mm
CONTENT_W = PAGE_W - 2 * MARGIN

# ── Styles ─────────────────────────────────────────────────────────────────────
HEADER_STYLE = ParagraphStyle(
    "header",
    fontName="Courier-Bold",
    fontSize=11,
    leading=14,
    textColor=colors.HexColor("#1a1a2e"),
    alignment=TA_LEFT,
    spaceAfter=4,
)

DIVIDER_STYLE = ParagraphStyle(
    "divider",
    fontName="Courier",
    fontSize=8,
    leading=10,
    textColor=colors.HexColor("#888888"),
    spaceAfter=6,
)

CODE_STYLE = ParagraphStyle(
    "code",
    fontName="Courier",
    fontSize=7.5,
    leading=10.5,
    textColor=colors.black,
    alignment=TA_LEFT,
)


# ── Page-number footer ─────────────────────────────────────────────────────────
def add_page_number(canvas, doc):
    """Draw page number centred at the bottom of every page."""
    canvas.saveState()
    canvas.setFont("Courier", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    text = f"Page {doc.page}"
    canvas.drawCentredString(PAGE_W / 2, 10 * mm, text)
    canvas.restoreState()


# ── Build flowables ────────────────────────────────────────────────────────────
def build_story(scripts: list) -> list:
    """
    Read each script and build a list of ReportLab flowables.
    Each script starts on a new page (except the first).
    """
    story = []
    divider = "\u2500" * 80   # horizontal box-drawing line

    for idx, path in enumerate(scripts):
        filename = os.path.basename(path)

        with open(path, encoding="utf-8") as f:
            source = f.read()

        if idx > 0:
            story.append(PageBreak())

        # Filename header
        story.append(Paragraph(f"File: {filename}", HEADER_STYLE))
        story.append(Paragraph(divider, DIVIDER_STYLE))
        story.append(Spacer(1, 2 * mm))

        # Source code — Preformatted preserves indentation and wraps long lines
        story.append(Preformatted(source, CODE_STYLE))

    return story


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    doc = SimpleDocTemplate(
        OUT_PATH,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=18 * mm,   # room for page number
        title="COM747 — Python Code Submission",
        author="Ulster University",
    )

    story = build_story(SCRIPTS)

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)

    size_kb = os.path.getsize(OUT_PATH) / 1024
    print(f"Saved -> {OUT_PATH}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
