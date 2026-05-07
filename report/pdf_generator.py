"""
LCIA — PDF Report Generator
=============================
Generates a comprehensive, multi-page PDF report using fpdf2.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
from fpdf.fonts import FontFace
from fpdf.enums import XPos, YPos

from core.similarity import FilePair, SimilarityMatrix
from utils.constants import RISK_COLORS, RISK_LABELS
from utils.file_handler import FileContent


# ──────────────────────────────────────────────
# Matplotlib Chart Helpers
# ──────────────────────────────────────────────

def save_chart_as_bytes(fig: plt.Figure) -> bytes:
    """Save a Matplotlib figure to a PNG byte stream.

    Args:
        fig: A Matplotlib figure object.

    Returns:
        PNG image data as bytes.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def generate_static_heatmap(sim_matrix: SimilarityMatrix) -> bytes:
    """Generate a static Seaborn heatmap for the PDF report.

    Returns:
        PNG image data as bytes.
    """
    df = sim_matrix.df.round(1)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Custom color map mimicking the UI risk levels
    cmap = sns.blend_palette(
        [RISK_COLORS["LOW"], RISK_COLORS["MEDIUM"], RISK_COLORS["HIGH"], RISK_COLORS["CRITICAL"]],
        as_cmap=True,
    )
    
    sns.heatmap(
        df,
        annot=True,
        fmt=".1f",
        cmap=cmap,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Similarity %"},
        ax=ax,
    )
    
    ax.set_title("Pairwise Code Similarity Matrix", pad=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    return save_chart_as_bytes(fig)


# ──────────────────────────────────────────────
# FPDF Core Class
# ──────────────────────────────────────────────

class LCIAReport(FPDF):
    """Custom FPDF class with branded header and footer."""

    def header(self):
        """Rendered at the top of every page (except the cover)."""
        if self.page_no() == 1:
            return  # No header on cover page
            
        self.set_font("helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, "LCIA - Code Integrity Analysis Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="R")
        self.line(10, 20, 200, 20)
        self.ln(10)

    def footer(self):
        """Rendered at the bottom of every page."""
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


# ──────────────────────────────────────────────
# Report Generator
# ──────────────────────────────────────────────

class PDFReportGenerator:
    """Generates the downloadable PDF analysis report."""

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        """Convert a hex color string to RGB tuple."""
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove emojis that cause FPDF encoding errors."""
        for emoji in ["🔴", "🟠", "🟡", "🟢", "✅"]:
            text = text.replace(emoji, "")
        return text.strip()

    @staticmethod
    def generate_report(
        analysis_results: Dict,
        similarity_matrix: SimilarityMatrix,
        file_contents: List[FileContent],
        heatmap_img_bytes: bytes,
    ) -> bytes:
        """Build the full PDF report document.

        Args:
            analysis_results: Dictionary of overall analysis results.
            similarity_matrix: The computed SimilarityMatrix object.
            file_contents: The uploaded file objects.
            heatmap_img_bytes: PNG bytes of the generated static heatmap.

        Returns:
            The raw PDF document as bytes.
        """
        overall = analysis_results["overall_report"]
        stats = analysis_results["summary_stats"]
        file_reports = analysis_results["file_reports"]
        
        pdf = LCIAReport()
        pdf.set_auto_page_break(auto=True, margin=15)

        # ──────────────────────────────────────────────
        # PAGE 1 — Cover Page
        # ──────────────────────────────────────────────
        pdf.add_page()
        
        # Dark background rectangle
        pdf.set_fill_color(22, 27, 34)  # Approximating the dark theme
        pdf.rect(0, 0, 210, 297, "F")
        
        # Title
        pdf.set_y(80)
        pdf.set_font("helvetica", "B", 24)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 15, "LCIA - Code Integrity Analysis Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        
        # Subtitle
        pdf.set_font("helvetica", "", 14)
        pdf.set_text_color(200, 200, 200)
        pdf.cell(0, 10, "Lexical Code Integrity Analyzer", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.ln(20)
        
        # Date & Time
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pdf.set_font("helvetica", "", 12)
        pdf.cell(0, 10, f"Analysis Date: {timestamp}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.cell(0, 10, f"Total Files Analyzed: {stats['total_files']}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.ln(15)
        
        # Overall Risk Badge
        risk_level = overall["overall_risk"]
        risk_label = RISK_LABELS.get(risk_level, risk_level).split(" ", 1)[-1]
        r, g, b = PDFReportGenerator._hex_to_rgb(RISK_COLORS.get(risk_level, "#95a5a6"))
        
        pdf.set_fill_color(r, g, b)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("helvetica", "B", 14)
        # Center the badge
        pdf.set_x(75)
        pdf.cell(60, 15, f"Overall Risk: {risk_label}", fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Reset colors for subsequent pages
        pdf.set_text_color(0, 0, 0)
        pdf.set_fill_color(255, 255, 255)
        
        # ──────────────────────────────────────────────
        # PAGE 2 — Executive Summary
        # ──────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("helvetica", "B", 18)
        pdf.cell(0, 10, "Executive Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)
        
        # Key Metrics Table
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(60, 10, "Metric", border=1, fill=False)
        pdf.cell(60, 10, "Value", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
        pdf.set_font("helvetica", "", 12)
        metrics = [
            ("Total Files", str(stats["total_files"])),
            ("Total Pairs Compared", str(stats["total_pairs"])),
            ("Average Similarity", f"{stats['avg_similarity']:.1f}%"),
            ("Maximum Similarity", f"{stats['max_similarity']:.1f}%"),
            ("Suspicious Pairs (>70%)", str(overall["total_suspicious_pairs"])),
        ]
        
        for name, value in metrics:
            pdf.cell(60, 10, name, border=1)
            pdf.cell(60, 10, value, border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            
        pdf.ln(10)
        
        # Assessment text
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 10, "Overall Assessment", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 12)
        summary = PDFReportGenerator._clean_text(overall["summary_text"])
        pdf.set_x(15)
        pdf.multi_cell(w=0, h=8, text=summary)
        pdf.ln(5)
        
        # Recommendations
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 10, "Recommendations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 12)
        for i, rec in enumerate(overall["recommendations"], 1):
            clean_rec = PDFReportGenerator._clean_text(rec)
            pdf.set_x(15)
            pdf.multi_cell(w=0, h=8, text=f"{i}. {clean_rec}")
            
        # ──────────────────────────────────────────────
        # PAGE 3 — Heatmap
        # ──────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("helvetica", "B", 18)
        pdf.cell(0, 10, "Similarity Heatmap", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)
        
        # Insert image from bytes
        # fpdf2 allows passing io.BytesIO directly to image()
        img_stream = io.BytesIO(heatmap_img_bytes)
        pdf.image(img_stream, x=15, w=180)
        
        pdf.ln(5)
        pdf.set_font("helvetica", "I", 10)
        pdf.set_x(15)
        pdf.multi_cell(w=0, h=6, text="How to read this chart: Darker red colors indicate higher code similarity between two files. The diagonal line represents a file compared against itself (100% similarity).")
        
        # ──────────────────────────────────────────────
        # PAGE 4 — File-by-File Analysis
        # ──────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("helvetica", "B", 18)
        pdf.cell(0, 10, "File Risk Analysis", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)
        
        # Sort files by max similarity
        sorted_reports = sorted(file_reports, key=lambda x: x["max_similarity"], reverse=True)
        
        with pdf.table(col_widths=(60, 30, 30)) as table:
            row = table.row()
            row.cell("Filename", style=FontFace(emphasis="B"))
            row.cell("Max Sim.", style=FontFace(emphasis="B"))
            row.cell("Risk Level", style=FontFace(emphasis="B"))
            
            for rep in sorted_reports:
                row = table.row()
                row.cell(rep["filename"])
                row.cell(f"{rep['max_similarity']:.1f}%")
                
                risk = rep["risk_level"]
                risk_label = RISK_LABELS.get(risk, risk).split(" ", 1)[-1]
                r, g, b = PDFReportGenerator._hex_to_rgb(RISK_COLORS.get(risk, "#000000"))
                
                # We can set text color for specific cells in fpdf2 via style
                # Unfortunately fpdf2 table API colored text is a bit complex, 
                # so we will use the legacy cell approach for this section if needed,
                # but fpdf2 table supports FontFace(color=(r,g,b)).
                row.cell(risk_label, style=FontFace(color=(r, g, b), emphasis="B"))
                
        # ──────────────────────────────────────────────
        # PAGE 5 — Flagged Pairs
        # ──────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("helvetica", "B", 18)
        pdf.cell(0, 10, "High-Risk File Pairs", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)
        
        high_risk_pairs = [p for p in similarity_matrix.pairs if p.similarity_pct > 40]
        high_risk_pairs.sort(key=lambda p: p.similarity_pct, reverse=True)
        
        if not high_risk_pairs:
            pdf.set_font("helvetica", "", 12)
            pdf.cell(0, 10, "No high-risk pairs detected.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            with pdf.table(col_widths=(45, 45, 30, 30)) as table:
                row = table.row()
                row.cell("File A", style=FontFace(emphasis="B"))
                row.cell("File B", style=FontFace(emphasis="B"))
                row.cell("Similarity", style=FontFace(emphasis="B"))
                row.cell("Risk Level", style=FontFace(emphasis="B"))
                
                for p in high_risk_pairs:
                    row = table.row()
                    row.cell(p.file_a)
                    row.cell(p.file_b)
                    row.cell(f"{p.similarity_pct:.1f}%")
                    
                    r, g, b = PDFReportGenerator._hex_to_rgb(RISK_COLORS.get(p.risk_level, "#000000"))
                    label = RISK_LABELS.get(p.risk_level, p.risk_level).split(" ", 1)[-1]
                    row.cell(label, style=FontFace(color=(r, g, b), emphasis="B"))

        # ──────────────────────────────────────────────
        # PAGE 6 — Methodology
        # ──────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("helvetica", "B", 18)
        pdf.cell(0, 10, "Methodology", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)
        
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 8, "TF-IDF Vectorization", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 12)
        pdf.set_x(15)
        pdf.multi_cell(w=0, h=6, text="Code files are processed as text documents. Term Frequency-Inverse Document Frequency (TF-IDF) reflects how important a word or structural token is to a file in the context of the entire codebase. This highlights distinctive naming conventions and unique code blocks.")
        pdf.ln(5)
        
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 8, "Cosine Similarity", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 12)
        pdf.set_x(15)
        pdf.multi_cell(w=0, h=6, text="The TF-IDF vectors are compared using Cosine Similarity, which measures the angle between vectors irrespective of file size. This allows fair comparison between small scripts and large modules.")
        pdf.ln(5)
        
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 8, "Risk Thresholds", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("helvetica", "", 12)
        
        with pdf.table(col_widths=(40, 40, 80)) as table:
            row = table.row()
            row.cell("Risk Level", style=FontFace(emphasis="B"))
            row.cell("Similarity", style=FontFace(emphasis="B"))
            row.cell("Description", style=FontFace(emphasis="B"))
            
            row = table.row()
            row.cell("Low", style=FontFace(color=PDFReportGenerator._hex_to_rgb(RISK_COLORS["LOW"])))
            row.cell("0% - 20%")
            row.cell("Standard minimal overlap.")
            
            row = table.row()
            row.cell("Medium", style=FontFace(color=PDFReportGenerator._hex_to_rgb(RISK_COLORS["MEDIUM"])))
            row.cell("21% - 40%")
            row.cell("Moderate shared boilerplate.")
            
            row = table.row()
            row.cell("High", style=FontFace(color=PDFReportGenerator._hex_to_rgb(RISK_COLORS["HIGH"])))
            row.cell("41% - 70%")
            row.cell("Significant overlap, requires review.")
            
            row = table.row()
            row.cell("Critical", style=FontFace(color=PDFReportGenerator._hex_to_rgb(RISK_COLORS["CRITICAL"])))
            row.cell("71% - 100%")
            row.cell("Near identical code. High plagiarism risk.")

        # Return the PDF buffer as bytes
        return bytes(pdf.output())
