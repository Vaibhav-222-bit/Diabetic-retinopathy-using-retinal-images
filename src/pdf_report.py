"""
Medical Screening PDF Report Generator.

Uses ReportLab to format an end-to-end clinical screening report containing:
  - Clinical Examination Metadata (Exam ID, Patient ID, Timestamp)
  - Visual Retinal Evidence: Original Fundus Photo & Grad-CAM Heatmap Overlay
  - RMT-T Deep Learning Prediction & Probability Distribution Table
  - Regional Explainability Analysis (Macula & Quadrants)
  - Grounded Clinical Knowledge retrieved via FAISS RAG
  - Referral Protocols & Actionable Follow-up Guidance
  - Formal Medical Disclaimer
"""

from pathlib import Path
from typing import Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


SEVERITY_COLORS = {
    "No_DR": colors.HexColor("#16a34a"),        # Green
    "Mild": colors.HexColor("#ca8a04"),         # Yellow/Gold
    "Moderate": colors.HexColor("#ea580c"),     # Orange
    "Severe": colors.HexColor("#dc2626"),       # Red
    "Proliferate_DR": colors.HexColor("#991b1b") # Dark Red
}


def create_screening_pdf(
    report_data: Dict,
    original_img_path: Path,
    overlay_img_path: Path,
    output_pdf_path: Path,
) -> Path:
    """
    Builds a professional multi-section clinical PDF screening report.
    """
    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748b"),
    )
    section_h1 = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
    )
    body_bold = ParagraphStyle(
        "BodyBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#475569"),
    )

    elements = []

    # 1. Header Banner
    meta = report_data.get("metadata", {})
    pred = report_data.get("prediction_summary", {})
    sections = report_data.get("sections", {})

    header_table_data = [
        [
            Paragraph("<b>AI RETINAL SCREENING REPORT</b>", title_style),
            Paragraph(
                f"<b>Exam ID:</b> {meta.get('exam_id', 'N/A')}<br/>"
                f"<b>Patient ID:</b> {meta.get('patient_id', 'N/A')}<br/>"
                f"<b>Date:</b> {meta.get('generated_at', 'N/A')}",
                subtitle_style,
            ),
        ]
    ]
    header_table = Table(header_table_data, colWidths=[340, 200])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
    ]))
    elements.append(header_table)
    elements.append(Spacer(1, 6))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=10))

    # 2. Executive Severity Badge & Metric Banner
    sev_key = pred.get("predicted_severity", "Moderate")
    badge_color = SEVERITY_COLORS.get(sev_key, colors.HexColor("#ea580c"))
    conf = pred.get("confidence_pct", 0.0)
    is_referable = pred.get("is_referable", False)

    badge_data = [
        [
            Paragraph(f"<font color='white'><b>PREDICTED SEVERITY</b><br/><font size=13><b>{pred.get('display_name', sev_key)}</b></font></font>", body_style),
            Paragraph(f"<b>CONFIDENCE</b><br/><font size=13 color='#0f172a'><b>{conf:.1f}%</b></font>", body_style),
            Paragraph(f"<b>TRIAGE STATUS</b><br/><font size=11 color='{'#b91c1c' if is_referable else '#15803d'}'><b>{'REFERABLE DR' if is_referable else 'NON-REFERABLE'}</b></font>", body_style),
        ]
    ]
    badge_table = Table(badge_data, colWidths=[270, 130, 140])
    badge_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), badge_color),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#f1f5f9")),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#fee2e2" if is_referable else "#dcfce7")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
    ]))
    elements.append(badge_table)
    elements.append(Spacer(1, 10))

    # 3. Visual Retinal Evidence & Probability Table Side-by-Side
    elements.append(Paragraph("<b>1. Retinal Fundus Evidence & Explainability Heatmap</b>", section_h1))

    # Images (resized to fit half page nicely)
    img_w, img_h = 2.1 * inch, 2.1 * inch
    rl_orig = RLImage(str(original_img_path), width=img_w, height=img_h)
    rl_over = RLImage(str(overlay_img_path), width=img_w, height=img_h)

    # Class probability table
    prob_dict = pred.get("probabilities", {})
    prob_rows = [["<b>Class (Severity)</b>", "<b>Prob</b>"]]
    for k in ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]:
        val = prob_dict.get(k, 0.0)
        is_winner = (k == sev_key)
        prefix = "<b>" if is_winner else ""
        suffix = " (★)</b>" if is_winner else ""
        prob_rows.append([
            Paragraph(f"{prefix}{k}{suffix}", body_style),
            Paragraph(f"{prefix}{val:.1f}%{suffix}", body_style),
        ])

    prob_table = Table(prob_rows, colWidths=[95, 45])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("PADDING", (0, 0), (-1, -1), 3.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
    ]))

    img_col_data = [
        [
            Paragraph("<b>Original Retinal Image</b>", subtitle_style),
            Paragraph("<b>Grad-CAM Salience Overlay</b>", subtitle_style),
            Paragraph("<b>Model Probabilities</b>", subtitle_style),
        ],
        [rl_orig, rl_over, prob_table],
    ]
    img_grid = Table(img_col_data, colWidths=[165, 165, 160])
    img_grid.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 1), (-1, 1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 2),
    ]))
    elements.append(img_grid)
    elements.append(Spacer(1, 8))

    # 4. Explainability Analysis
    elements.append(Paragraph("<b>2. Model Evidence & Salience Attribution</b>", section_h1))
    elements.append(Paragraph(sections.get("model_evidence", "No evidence summary provided."), body_style))
    elements.append(Spacer(1, 8))

    # 5. Grounded Clinical Knowledge (from RAG)
    elements.append(Paragraph("<b>3. Grounded Clinical Knowledge (Retrieved via RAG)</b>", section_h1))
    elements.append(Paragraph(sections.get("grounded_knowledge", "No knowledge chunks retrieved."), body_style))
    elements.append(Spacer(1, 8))

    # 6. Clinical Screening Recommendations & Referral Protocol
    elements.append(Paragraph("<b>4. Clinical Referral Recommendations & Follow-Up Protocol</b>", section_h1))
    rec_text = sections.get("actionable_recommendations", "Refer to ophthalmology.")
    rec_box_data = [[Paragraph(rec_text.replace("\n", "<br/>"), body_style)]]
    rec_box = Table(rec_box_data, colWidths=[540])
    rec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94a3b8")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    elements.append(rec_box)
    elements.append(Spacer(1, 10))

    # 7. Mandatory Medical Disclaimer Box
    elements.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#94a3b8"), spaceAfter=6))
    disc_text = sections.get("medical_disclaimer", "For research screening purposes only.")
    elements.append(Paragraph(f"<b>LEGAL & CLINICAL DISCLAIMER:</b> {disc_text}", disclaimer_style))

    # Build document
    doc.build(elements)
    print(f"[PDF] Report successfully generated at: {output_pdf_path}")
    return output_pdf_path
