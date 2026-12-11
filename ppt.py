"""ppt.py - turn a slide outline (from llm.slide_outline) into a .pptx file."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2E, 0x86, 0xAB)
TEXT = RGBColor(0x33, 0x33, 0x33)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xC9, 0xD3, 0xE3)


def _style_runs(paragraph, size, color, bold=False):
    for run in paragraph.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def build_pptx(outline, path, subtitle="Generated from notebook sources"):
    """outline: {'title': str, 'slides': [{'title','bullets','notes'}]}.
    Saves to path and returns it."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)   # 16:9
    prs.slide_height = Inches(7.5)

    # ----- title slide -----
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = NAVY
    title = s.shapes.title
    title.left, title.top = Inches(0.9), Inches(2.3)
    title.width, title.height = Inches(11.5), Inches(2.0)
    title.text_frame.text = outline.get("title", "Presentation")
    title.text_frame.word_wrap = True
    title.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    p = title.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    _style_runs(p, 40 if len(outline.get("title", "")) < 60 else 32,
                WHITE, bold=True)
    sub = s.placeholders[1]
    sub.left, sub.top = Inches(0.9), Inches(4.5)
    sub.width, sub.height = Inches(11.5), Inches(1.0)
    sub.text_frame.text = subtitle
    sp = sub.text_frame.paragraphs[0]
    sp.alignment = PP_ALIGN.LEFT
    _style_runs(sp, 20, LIGHT)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(4.4),
                             Inches(1.5), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    # ----- content slides -----
    for item in outline.get("slides", []):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        t = s.shapes.title
        t.left, t.top = Inches(0.9), Inches(0.5)
        t.width, t.height = Inches(11.5), Inches(1.1)
        t.text_frame.text = item.get("title", "")
        t.text_frame.word_wrap = True
        t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        tp = t.text_frame.paragraphs[0]
        tp.alignment = PP_ALIGN.LEFT
        _style_runs(tp, 32 if len(item.get("title", "")) <= 50 else 26,
                    NAVY, bold=True)

        body = s.placeholders[1]
        bullets = [b for b in item.get("bullets", []) if b]
        if bullets:
            body.left, body.top = Inches(0.9), Inches(1.9)
            body.width, body.height = Inches(11.5), Inches(4.9)
            total = sum(len(b) for b in bullets)
            size = 26 if total < 250 else 22 if total < 400 else 18
            tf = body.text_frame
            tf.word_wrap = True
            for i, b in enumerate(bullets):
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.text = b
                para.space_after = Pt(12)
                _style_runs(para, size, TEXT)
        else:  # no bullets: remove the empty placeholder
            body._element.getparent().remove(body._element)

        accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0,
                                    Inches(0.25), prs.slide_height)
        accent.fill.solid()
        accent.fill.fore_color.rgb = ACCENT
        accent.line.fill.background()

        if item.get("notes"):
            s.notes_slide.notes_text_frame.text = item["notes"]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
    return path
