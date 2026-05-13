import csv
import io
import json
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_pdf_report(user, farm, inputs, prediction_text, pred_date, filename):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Agriculture Monitoring Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"<b>User:</b> {user.full_name} ({user.email})", styles["Normal"]))
    story.append(Paragraph(f"<b>Generated:</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]))
    story.append(Spacer(1, 12))
    if farm:
        story.append(Paragraph("<b>Farm</b>", styles["Heading2"]))
        story.append(Paragraph(f"Name: {farm.farm_name}", styles["Normal"]))
        story.append(Paragraph(f"Location: {farm.location_name or '-'}", styles["Normal"]))
        story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Inputs</b>", styles["Heading2"]))
    if isinstance(inputs, dict):
        for k, v in inputs.items():
            story.append(Paragraph(f"{k}: {v}", styles["Normal"]))
    else:
        story.append(Paragraph(str(inputs), styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Prediction</b>", styles["Heading2"]))
    story.append(Paragraph(prediction_text or "-", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"<b>Prediction date:</b> {pred_date}", styles["Normal"]))
    doc.build(story)
    buf.seek(0)
    return buf.read()


def build_csv_report(rows, headers):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    for row in rows:
        w.writerow(row)
    return buf.getvalue().encode("utf-8")
