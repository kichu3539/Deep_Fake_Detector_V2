import json
from datetime import datetime, timezone
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.config import get_settings
from backend.models.analysis import Analysis


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def generate_forensic_pdf_report(analysis: Analysis) -> Path:
    """Generates a structured, tamper-evident PDF forensic report for a completed analysis."""
    settings = get_settings()
    report_path = settings.reports_dir / f"report_{analysis.id}.pdf"

    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"VeriLens Forensic Report - {analysis.id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1e293b"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#4f46e5"), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    mono_style = ParagraphStyle("Mono", parent=styles["Code"], fontSize=8, leading=11)

    story = [
        Paragraph("VeriLens Digital Media Forensics Report", title_style),
        Paragraph(
            f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | Analysis ID: {analysis.id}",
            body_style,
        ),
        Spacer(1, 8),
    ]

    # 1. File & Verdict Summary Table
    classification = (analysis.classification.value if analysis.classification else "inconclusive").replace("_", " ").upper()
    summary_rows = [
        ["Original Filename", analysis.original_filename],
        ["Media Type / MIME", f"{analysis.media_type.value.upper()} ({analysis.mime_type})"],
        ["File Size", f"{analysis.file_size_bytes:,} bytes"],
        ["SHA-256 Digest", analysis.file_sha256],
        ["Classification", classification],
        ["Risk Level", analysis.risk_level or "Indeterminate"],
        ["AI Score / Human Score", f"{_fmt_pct(analysis.ai_score)} / {_fmt_pct(analysis.human_score)}"],
        ["Model Confidence", _fmt_pct(analysis.model_confidence)],
        ["Primary Model", f"{analysis.primary_model_name} v{analysis.primary_model_version}" if analysis.primary_model_name else "None configured"],
        ["Processing Time", f"{analysis.processing_ms or 0} ms"],
    ]

    table = Table(summary_rows, colWidths=[48 * mm, 126 * mm])
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(table)

    # 2. Assessment & Disclaimer
    story.append(Paragraph("Forensic Assessment", h2_style))
    story.append(Paragraph(analysis.explanation_text or "No explanation recorded.", body_style))

    # 3. Evidence Signals
    evidence = json.loads(analysis.evidence_json) if analysis.evidence_json else []
    if evidence:
        story.append(Paragraph("Observed Forensic Signals", h2_style))
        for item in evidence:
            story.append(Paragraph(f"&bull; {item}", body_style))

    # 4. Embedded Visual Artifacts (for Image analyses)
    artifact_dir = settings.processed_dir / analysis.id
    for label, fname in [
        ("Error Level Analysis (ELA) Residual Map", "ela_heatmap.png"),
        ("Model Attention / Saliency Heatmap", "saliency_heatmap.png"),
        ("Annotated Face Regions", "annotated_faces.png"),
    ]:
        img_path = artifact_dir / fname
        if img_path.exists():
            story.append(Paragraph(label, h2_style))
            story.append(RLImage(str(img_path), width=110 * mm, height=75 * mm, kind="proportional"))

    # 5. Chain of Custody
    story.append(Paragraph("Chain of Custody & Integrity Notice", h2_style))
    story.append(
        Paragraph(
            "A matching SHA-256 digest verifies byte-level file identity only; it does not independently prove "
            "authenticity or origin. Automated deepfake detection is probabilistic.",
            mono_style,
        )
    )

    doc.build(story)
    return report_path