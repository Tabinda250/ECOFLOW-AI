"""
modules/report_generator.py
EcoFlow AI — CSV and PDF report generation
"""

import io
import csv
import datetime
import pandas as pd
from typing import Dict, Any, Optional


# ---------------------------------------------------------------------------
# CSV Report
# ---------------------------------------------------------------------------

def generate_csv_report(
    df: pd.DataFrame,
    predictions: Optional[pd.DataFrame] = None,
    model_metrics: Optional[Dict[str, Any]] = None,
    route_results: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a comprehensive CSV report as UTF-8 bytes including dataset summary,
    actual model metrics, route optimization summary (when available), and records.
    """
    output = io.StringIO()
    writer = csv.writer(output)

    work = df.copy() if df is not None else pd.DataFrame()
    if "waste_quantity_kg" in work.columns:
        work["waste_quantity_kg"] = pd.to_numeric(work["waste_quantity_kg"], errors="coerce")

    writer.writerow(["EcoFlow AI - Waste Management Report"])
    writer.writerow(["Generated:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])

    # Dataset summary
    writer.writerow(["DATASET SUMMARY"])
    writer.writerow(["Total Records", len(work)])
    if "location" in work.columns:
        writer.writerow(["Locations", int(work["location"].dropna().nunique())])
    if "date" in work.columns:
        dates = pd.to_datetime(work["date"], errors="coerce").dropna()
        if not dates.empty:
            writer.writerow(["Date Range", f"{dates.min().date()} to {dates.max().date()}"])
    if "waste_quantity_kg" in work.columns:
        valid_w = work["waste_quantity_kg"].dropna()
        if not valid_w.empty:
            writer.writerow(["Total Waste (kg)", round(float(valid_w.sum()), 2)])
            writer.writerow(["Avg Waste/Record (kg)", round(float(valid_w.mean()), 2)])
    writer.writerow([])

    # Model metrics
    if model_metrics:
        writer.writerow(["MODEL PERFORMANCE (RECURSIVE MULTI-DAY OUT-OF-SAMPLE TEST)"])
        writer.writerow(["Model", "MAE (kg)", "RMSE (kg)", "R2 Score"])
        for model_name, metrics in model_metrics.items():
            if isinstance(metrics, dict):
                writer.writerow([
                    model_name,
                    metrics.get("mae", "N/A"),
                    metrics.get("rmse", "N/A"),
                    metrics.get("r2", "N/A"),
                ])
        writer.writerow([])

    # Route optimization summary
    if route_results and "optimized_distance_km" in route_results:
        writer.writerow(["ROUTE OPTIMIZATION SUMMARY (STRAIGHT-LINE HAVERSINE ESTIMATE)"])
        writer.writerow(["Solver Engine", route_results.get("solver_used", "N/A")])
        writer.writerow(["Depot", route_results.get("depot", "N/A")])
        writer.writerow(["Original Distance (km)", route_results.get("original_distance_km", "N/A")])
        writer.writerow(["Optimized Distance (km)", route_results.get("optimized_distance_km", "N/A")])
        writer.writerow(["Distance Saved (km)", route_results.get("distance_saved_km", "N/A")])
        writer.writerow(["Percentage Reduction (%)", route_results.get("percentage_reduction", "N/A")])
        writer.writerow(["Original Route", " -> ".join(str(x) for x in route_results.get("original_route", []))])
        writer.writerow(["Optimized Route", " -> ".join(str(x) for x in route_results.get("optimized_route", []))])
        writer.writerow([])

    # Predictions
    if predictions is not None and not predictions.empty:
        writer.writerow(["FORECAST PREDICTIONS"])
        predictions.to_csv(output, index=False, lineterminator="\n")
        writer.writerow([])

    # Raw dataset (vectorized pandas CSV serialization — ~40x faster than iterrows)
    writer.writerow(["ACTIVE DATASET RECORDS"])
    if not work.empty:
        work.to_csv(output, index=False, lineterminator="\n")

    return output.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# PDF Report
# ---------------------------------------------------------------------------

def generate_pdf_report(
    df: pd.DataFrame,
    model_metrics: Optional[Dict[str, Any]] = None,
    priority_locations: Optional[list] = None,
    route_results: Optional[Dict[str, Any]] = None,
    high_threshold: float = 12.0,
    med_threshold: float = 7.0,
) -> bytes:
    """
    Generate a clean, formatted PDF management report as bytes using ReportLab.
    Safely handles missing model metrics, missing route results, and non-numeric values.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        )
        from reportlab.lib.enums import TA_CENTER
    except ImportError:
        raise ImportError("reportlab is required for PDF generation. Install with: pip install reportlab")

    work = df.copy() if df is not None else pd.DataFrame()
    if "waste_quantity_kg" in work.columns:
        work["waste_quantity_kg"] = pd.to_numeric(work["waste_quantity_kg"], errors="coerce")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "EcoTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#123D32"),
        spaceAfter=4,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )
    subtitle_style = ParagraphStyle(
        "EcoSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#16866A"),
        spaceAfter=2,
        alignment=TA_CENTER,
    )
    section_style = ParagraphStyle(
        "EcoSection",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#123D32"),
        spaceBefore=14,
        spaceAfter=6,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    body_style = ParagraphStyle(
        "EcoBody",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#14251F"),
        spaceAfter=4,
    )
    cell_style = ParagraphStyle(
        "EcoCell",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#14251F"),
    )
    footer_style = ParagraphStyle(
        "EcoFooter",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.grey,
        alignment=TA_CENTER,
        spaceBefore=18,
    )

    TABLE_HEADER_COLOR = colors.HexColor("#123D32")
    TABLE_ROW_ALT = colors.HexColor("#E8EDE4")
    TABLE_GRID = colors.HexColor("#C5C5C5")

    def make_table(data, col_widths=None):
        t = Table(data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEADER_COLOR),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, TABLE_GRID),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TABLE_ROW_ALT]),
            ("FONTSIZE", (0, 1), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]
        t.setStyle(TableStyle(style_cmds))
        return t

    story = []

    # --- Header ---
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("EcoFlow AI", title_style))
    story.append(Paragraph("AI-Based Waste Generation Prediction & Smart Collection Report", subtitle_style))
    story.append(Paragraph(
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        subtitle_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#16866A")))
    story.append(Spacer(1, 0.4 * cm))

    # --- 1. Dataset Summary ---
    story.append(Paragraph("1. Dataset Summary", section_style))
    summary_data = [["Metric", "Value"]]
    summary_data.append(["Total Records", str(len(work))])
    if "location" in work.columns:
        summary_data.append(["Number of Locations", str(int(work["location"].dropna().nunique()))])
    if "date" in work.columns:
        dates = pd.to_datetime(work["date"], errors="coerce").dropna()
        if not dates.empty:
            summary_data.append(["Date Range", f"{dates.min().date()} to {dates.max().date()}"])
            summary_data.append(["Unique Recorded Days", str(int(dates.nunique()))])
    if "waste_quantity_kg" in work.columns:
        valid_w = work["waste_quantity_kg"].dropna()
        if not valid_w.empty:
            summary_data.append(["Total Waste (kg)", f"{float(valid_w.sum()):,.2f}"])
            summary_data.append(["Average Waste/Record (kg)", f"{float(valid_w.mean()):.2f}"])
            summary_data.append(["Maximum Single Record (kg)", f"{float(valid_w.max()):.2f}"])
        summary_data.append(["Missing Waste Values", str(int(work["waste_quantity_kg"].isna().sum()))])
    story.append(make_table(summary_data, col_widths=[8.5 * cm, 8.5 * cm]))

    # --- 2. Model Performance ---
    story.append(Paragraph("2. Machine Learning Performance (Leakage-Free Recursive Multi-Day Test)", section_style))
    if model_metrics:
        perf_data = [["Model", "MAE (kg)", "RMSE (kg)", "R2 Score"]]
        for name, metrics in model_metrics.items():
            if isinstance(metrics, dict):
                perf_data.append([
                    str(name),
                    str(metrics.get("mae", "N/A")),
                    str(metrics.get("rmse", "N/A")),
                    str(metrics.get("r2", "N/A")),
                ])
        story.append(make_table(perf_data, col_widths=[6 * cm, 3.6 * cm, 3.7 * cm, 3.7 * cm]))
    else:
        story.append(Paragraph("Models have not been trained in the current session yet.", body_style))

    # --- 3. Priority Locations ---
    story.append(Paragraph("3. Forecasted Priority Locations", section_style))
    if priority_locations:
        prio_data = [["Rank", "Location", "Forecasted Waste (kg)", "Priority Level"]]
        for i, (loc, waste) in enumerate(priority_locations[:12], 1):
            w_val = float(waste)
            priority = "HIGH" if w_val >= high_threshold else ("MEDIUM" if w_val >= med_threshold else "NORMAL")
            prio_data.append([str(i), str(loc), f"{w_val:.2f}", priority])
        story.append(make_table(prio_data, col_widths=[2 * cm, 7 * cm, 4.5 * cm, 3.5 * cm]))
    else:
        story.append(Paragraph("No individual location forecasts generated yet. Run Waste Prediction to populate.", body_style))

    # --- 4. Route Optimization ---
    story.append(Paragraph("4. Route Optimization Results (Haversine Straight-Line Basis)", section_style))
    if route_results and "optimized_distance_km" in route_results:
        opt_route_str = " -> ".join(str(r) for r in route_results.get("optimized_route", []))
        orig_route_str = " -> ".join(str(r) for r in route_results.get("original_route", []))
        route_data = [
            ["Metric", "Value"],
            ["Active Solver", Paragraph(str(route_results.get("solver_used", "N/A")), cell_style)],
            ["Designated Depot", str(route_results.get("depot", "N/A"))],
            ["Original Sequential Distance (km)", str(route_results.get("original_distance_km", "N/A"))],
            ["Optimized Tour Distance (km)", str(route_results.get("optimized_distance_km", "N/A"))],
            ["Estimated Distance Saved (km)", str(route_results.get("distance_saved_km", "N/A"))],
            ["Estimated Reduction (%)", f"{route_results.get('percentage_reduction', 0.0)}%"],
            ["Original Route", Paragraph(orig_route_str, cell_style)],
            ["Optimized Route", Paragraph(opt_route_str, cell_style)],
        ]
        story.append(make_table(route_data, col_widths=[6.5 * cm, 10.5 * cm]))
    else:
        story.append(Paragraph("No route optimization computed yet. Run Smart Route Optimizer to include routing results.", body_style))

    # --- 5. Per-Location Statistics ---
    story.append(Paragraph("5. Per-Location Historical Statistics", section_style))
    if "location" in work.columns and "waste_quantity_kg" in work.columns and not work["waste_quantity_kg"].dropna().empty:
        loc_stats = (
            work.dropna(subset=["waste_quantity_kg"])
            .groupby("location")["waste_quantity_kg"]
            .agg(["mean", "sum", "max", "min"])
            .reset_index()
            .round(2)
        )
        loc_data = [["Location", "Mean (kg)", "Total (kg)", "Max (kg)", "Min (kg)"]]
        for _, row in loc_stats.iterrows():
            loc_data.append([
                str(row["location"]),
                str(row["mean"]),
                str(row["sum"]),
                str(row["max"]),
                str(row["min"]),
            ])
        story.append(make_table(loc_data, col_widths=[5.4 * cm, 2.9 * cm, 2.9 * cm, 2.9 * cm, 2.9 * cm]))
    else:
        story.append(Paragraph("No numeric location waste records available.", body_style))

    # --- Footer ---
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#C5A66A")))
    story.append(Paragraph(
        "Note: Bundled dataset is synthetic demo data. Coordinates are simulated demonstration coordinates. "
        "Distances are straight-line Haversine estimates (not road distances). Vehicle capacity (CVRP) is a future enhancement. "
        "EcoFlow AI v1.0.0",
        footer_style,
    ))

    doc.build(story)
    return buffer.getvalue()
