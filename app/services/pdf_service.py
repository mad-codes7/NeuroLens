import io
import base64
import textwrap
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

def sanitize_text(s):
    """Return a reasonably safe unicode string for PDF output."""
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)

    repl = {
        '\u2014': '-',
        '\u2013': '-',
        '\u2018': "'",
        '\u2019': "'",
        '\u201c': '"',
        '\u201d': '"',
        '\u2026': '...',
        '\u00a0': ' ',
    }
    for k, v in repl.items():
        s = s.replace(k, v)

    s = ''.join(ch for ch in s if ch == '\n' or ch == '\t' or (31 < ord(ch) < 0x10FFFF))
    return s

def draw_wrapped_text(c, x, y, text, max_width, leading=14, font_name='Helvetica', font_size=11):
    c.setFont(font_name, font_size)
    lines = []
    for paragraph in str(text).split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            lines.append('')
            continue
        approx_chars = max(40, int(max_width / (font_size * 0.6)))
        w = textwrap.fill(paragraph, width=approx_chars)
        for ln in w.split('\n'):
            lines.append(ln)

    for ln in lines:
        c.drawString(x, y, ln)
        y -= leading
    return y

def generate_pdf_universal(data, chart_base64=None, title="NeuroLens Report"):
    """Create a PDF (ReportLab) and return an io.BytesIO buffer ready to send_file."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    margin_x = 50
    y = height - 50

    # TITLE
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin_x, y, sanitize_text(title))
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(margin_x, y, "Generated on: " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    y -= 30

    def add_section(name):
        nonlocal y
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin_x, y, sanitize_text(name))
        y -= 18
        c.setFont("Helvetica", 10)

    # SUMMARY
    add_section("Summary")
    for key in ["face_emotion", "voice_emotion", "gender", "posture"]:
        if key in data:
            line = f"{key.replace('_',' ').title()}: {data.get(key)}"
            y = draw_wrapped_text(c, margin_x, y, sanitize_text(line), max_width=width - 2 * margin_x)
            y -= 6
    y -= 8

    # OCEAN
    if "ocean_scores" in data and data.get('ocean_scores'):
        add_section("Personality (OCEAN)")
        for k, v in data['ocean_scores'].items():
            line = f"{k}: {int(v*100)}%"
            y = draw_wrapped_text(c, margin_x, y, sanitize_text(line), max_width=width - 2 * margin_x)
            y -= 4
        y -= 8

    # TRANSCRIPT
    if "transcript_data" in data and data.get('transcript_data') and data['transcript_data'].get('text'):
        td = data['transcript_data']
        add_section("Speech Analysis")
        y = draw_wrapped_text(c, margin_x, y, f"Words Per Minute: {td.get('wpm')}", max_width=width - 2 * margin_x)
        y -= 4
        y = draw_wrapped_text(c, margin_x, y, f"Filler Words: {td.get('fillers')}", max_width=width - 2 * margin_x)
        y -= 6
        transcript_text = sanitize_text(td.get('text', ''))
        y = draw_wrapped_text(c, margin_x, y, "Transcript:", max_width=width - 2 * margin_x)
        y -= 6
        y = draw_wrapped_text(c, margin_x + 8, y, transcript_text, max_width=width - 2 * margin_x - 8)
        y -= 8

    # RECOMMENDATIONS
    if "recommendations" in data and data.get('recommendations'):
        add_section("Recommendations")
        for r in data['recommendations']:
            y = draw_wrapped_text(c, margin_x + 8, y, f"- {sanitize_text(r)}", max_width=width - 2 * margin_x - 8)
            y -= 4
        y -= 8

    # CHART IMAGE
    if chart_base64:
        try:
            img_bytes = base64.b64decode(chart_base64.split(',')[-1])
            img = ImageReader(io.BytesIO(img_bytes))
            img_w = width - 2 * margin_x
            img_h = img_w * 0.45
            if y - img_h < 80:
                c.showPage()
                y = height - 50
            c.drawImage(img, margin_x, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True)
            y -= (img_h + 10)
        except Exception as e:
            print("Chart image error:", e)
            y = draw_wrapped_text(c, margin_x, y, "Chart image unavailable.", max_width=width - 2 * margin_x)

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer
