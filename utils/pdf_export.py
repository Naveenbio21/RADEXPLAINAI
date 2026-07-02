import os
import re
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer, HRFlowable, Table, TableStyle, ListFlowable, \
    ListItem
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import grey, HexColor
from reportlab.lib.units import inch


def export_pdf(save_path, data, ai_note, image_path=None):
    # டைரக்டரி இருப்பதை உறுதி செய்தல்
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    styles = getSampleStyleSheet()

    # Custom Styles
    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=HexColor("#2c3e50"),
        spaceAfter=12
    )

    section_style = ParagraphStyle(
        'SectionStyle',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=HexColor("#2980b9"),
        spaceBefore=10,
        spaceAfter=8
    )

    disclaimer_style = styles["Normal"].clone('Disclaimer')
    disclaimer_style.fontSize = 8
    disclaimer_style.textColor = grey
    disclaimer_style.alignment = 1

    doc = SimpleDocTemplate(save_path, pagesize=A4)
    content = []

    # --- Header ---
    content.append(Paragraph("RadExplainAI - Clinical Diagnostic Report", title_style))
    content.append(HRFlowable(width="100%", thickness=2, color=HexColor("#2c3e50")))
    content.append(Spacer(1, 15))

    # --- Section 1: Patient Information ---
    patient_info = [
        [Paragraph(f"<b>Patient Name:</b> {data.get('name', 'N/A')}", styles["Normal"]),
         Paragraph(f"<b>Age:</b> {data.get('age', 'N/A')}", styles["Normal"])],
        [Paragraph(f"<b>Date:</b> {data.get('date', 'N/A')}", styles["Normal"]),
         Paragraph(f"<b>Modality:</b> Digital Radiograph", styles["Normal"])]
    ]

    info_table = Table(patient_info, colWidths=[3 * inch, 3 * inch])
    info_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    content.append(info_table)
    content.append(Spacer(1, 10))

    # --- Section 2: Clinical Finding Summary ---
    content.append(Paragraph("Clinical Summary", section_style))
    content.append(Paragraph(f"<b>Primary Detection:</b> {data.get('finding', 'N/A')}", styles["Normal"]))
    content.append(Paragraph(f"<b>AI Confidence Level:</b> {data.get('conf', '0')}%", styles["Normal"]))
    content.append(Spacer(1, 10))

    # --- Section 3: Radiograph Image ---
    if image_path and os.path.exists(image_path):
        content.append(Paragraph("Analyzed Radiograph", section_style))
        try:
            img = Image(image_path, width=3.8 * inch, height=3.0 * inch, kind='proportional')
            img.hAlign = 'LEFT'
            content.append(img)
            content.append(Spacer(1, 15))
        except Exception as e:
            content.append(Paragraph(f"<i>(Image rendering error: {str(e)})</i>", styles["Normal"]))

    # --- Section 4: AI Detailed Analysis (Converted to List) ---
    content.append(Paragraph("Detailed Findings & Observations", section_style))

    if ai_note:
        # HTML டேக்குகளை நீக்குதல்
        clean_note = re.sub('<[^<]+?>', '', ai_note)

        # அறிக்கையை வரிகளாகப் பிரித்தல்
        lines = clean_note.split('\n')
        list_items = []

        for line in lines:
            line = line.strip()
            if line:
                # வரி எண்களுடன் தொடங்கினால் (எ.கா: 1. Lungs) அதை மட்டும் எடுத்து பட்டியலிடுதல்
                formatted_line = re.sub(r'^\d+\.\s*', '', line)
                list_items.append(ListItem(Paragraph(formatted_line, styles["Normal"])))

        if list_items:
            # Bullet points ஆக மாற்றுதல்
            findings_list = ListFlowable(
                list_items,
                bulletType='bullet',
                start='bulletchar',
                bulletFontName='Helvetica',
                leftIndent=20,
                bulletOffsetY=-2
            )
            content.append(findings_list)
    else:
        content.append(Paragraph("No detailed analysis notes available.", styles["Normal"]))

    content.append(Spacer(1, 30))

    # --- Footer ---
    content.append(HRFlowable(width="100%", thickness=1, color=grey))
    content.append(Spacer(1, 5))
    content.append(Paragraph(
        "<b>LEGAL DISCLAIMER:</b> This AI-generated report is for preliminary screening only. "
        "It must be reviewed and verified by a qualified Radiologist before clinical action.",
        disclaimer_style
    ))

    doc.build(content)
    return save_path