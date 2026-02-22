# report_generator.py
# A small repro of the report generator (kept compatible)

from fpdf import FPDF
from PIL import Image
import io
import base64
import os
import uuid

class PDF(FPDF):
    def header(self):
        self.set_font('Arial','B',16)
        self.cell(0,10,'NeuroLens Report',0,1,'C')
        self.ln(5)
    def add_section(self, t):
        self.set_font('Arial','B',12)
        self.set_fill_color(255,237,213)
        self.cell(0,10,t,0,1,'L',True)
        self.ln(4)
    def add_kv(self, k, v):
        self.set_font('Arial','B',10)
        self.cell(50,8,k)
        self.set_font('Arial','')
        self.cell(0,8,str(v),0,1)
    def add_multi(self, t):
        self.set_font('Arial','',10)
        self.multi_cell(0,5,t)
        self.ln(2)

def create(data, chart_b64):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font('Arial','',10)
    pdf.add_section('Summary')
    pdf.add_kv('Face:', data.get('face_emotion'))
    pdf.add_kv('Voice:', data.get('voice_emotion'))
    pdf.add_kv('Gender:', data.get('gender'))
    pdf.add_kv('Posture:', data.get('posture'))
    pdf.ln(5)

    if 'transcript_data' in data:
        td = data['transcript_data']
        pdf.add_section('Speech Analysis')
        pdf.add_kv('WPM:', f"{td.get('wpm')} (Target: 120-150)")
        pdf.add_kv('Fillers:', str(td.get('fillers')))
        pdf.ln(2)
        pdf.add_multi(td.get('text','')[:500] + "...")
        pdf.ln(5)

    pdf.add_section('Personality Profile')
    if chart_b64:
        try:
            img_data = base64.b64decode(chart_b64.split(',')[-1])
            img = Image.open(io.BytesIO(img_data))
            temp_path = os.path.join('static', f"tmp_chart_{uuid.uuid4().hex}.png")
            img.save(temp_path)
            pdf.image(temp_path, x=20, w=150)
            os.remove(temp_path)
        except Exception:
            pdf.cell(0,10,'[Chart Error]',0,1,'C')
    pdf.ln(5)
    pdf.add_section('Recommendations')
    for r in data.get('recommendations', []):
        pdf.add_multi(f'- {r}')
    return pdf
