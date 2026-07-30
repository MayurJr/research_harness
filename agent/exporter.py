"""
agent/exporter.py — Export utilities for research reports.

Converts FinalReport.full_markdown to various output formats:
  - .md  (plain markdown file — no dependencies)
  - .pdf (requires: pip install markdown2 weasyprint)
  - .docx (requires: pip install python-docx markdown2)

These functions are **not wired to a UI** yet — they are a clean API
ready for future FastAPI endpoints or UI download buttons.

Usage::

    from agent.exporter import export_markdown, export_pdf, export_docx
    from models.result import FinalReport

    report: FinalReport = ...
    export_markdown(report, "output/report.md")
    export_pdf(report, "output/report.pdf")
    export_docx(report, "output/report.docx")
"""
from __future__ import annotations

import os
from pathlib import Path

from models.result import FinalReport


def _ensure_dir(path: str) -> None:
    """Create parent directories for *path* if they don't exist."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


# ── Markdown Export ──────────────────────────────────────────────────────────

def export_markdown(report: FinalReport, output_path: str) -> str:
    """
    Write the full markdown report to a ``.md`` file.

    Parameters
    ----------
    report:
        A FinalReport with ``full_markdown`` populated.
    output_path:
        Destination file path (e.g. ``reports/my_report.md``).

    Returns
    -------
    str
        The absolute path of the written file.
    """
    _ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report.full_markdown)
    return os.path.abspath(output_path)


# ── PDF Export ───────────────────────────────────────────────────────────────

def export_pdf(report: FinalReport, output_path: str) -> str:
    """
    Convert the full markdown report to a styled PDF.

    Requires ``markdown2`` and ``weasyprint``::

        pip install markdown2 weasyprint

    Parameters
    ----------
    report:
        A FinalReport with ``full_markdown`` populated.
    output_path:
        Destination file path (e.g. ``reports/my_report.pdf``).

    Returns
    -------
    str
        The absolute path of the written file.

    Raises
    ------
    ImportError
        If required libraries are not installed.
    """
    try:
        import markdown2
    except ImportError:
        raise ImportError(
            "PDF export requires 'markdown2'. Install with: pip install markdown2"
        )
    try:
        from weasyprint import HTML
    except ImportError:
        raise ImportError(
            "PDF export requires 'weasyprint'. Install with: pip install weasyprint"
        )

    _ensure_dir(output_path)

    # Convert markdown → HTML with extras for tables, fenced code, etc.
    html_body = markdown2.markdown(
        report.full_markdown,
        extras=[
            "tables",
            "fenced-code-blocks",
            "header-ids",
            "cuddled-lists",
            "break-on-newline",
        ],
    )

    # Wrap in a styled HTML document
    styled_html = f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
    body {{
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        max-width: 800px;
        margin: 40px auto;
        padding: 0 20px;
        line-height: 1.7;
        color: #1a1a2e;
        font-size: 14px;
    }}
    h1 {{
        color: #16213e;
        border-bottom: 3px solid #0f3460;
        padding-bottom: 10px;
        font-size: 24px;
    }}
    h2 {{
        color: #0f3460;
        border-bottom: 1px solid #e0e0e0;
        padding-bottom: 6px;
        margin-top: 32px;
        font-size: 20px;
    }}
    h3 {{
        color: #533483;
        margin-top: 24px;
        font-size: 16px;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 16px 0;
        font-size: 13px;
    }}
    th, td {{
        border: 1px solid #ccc;
        padding: 8px 12px;
        text-align: left;
    }}
    th {{
        background-color: #0f3460;
        color: white;
        font-weight: 600;
    }}
    tr:nth-child(even) {{
        background-color: #f8f9fa;
    }}
    blockquote {{
        border-left: 4px solid #0f3460;
        margin: 16px 0;
        padding: 12px 20px;
        background-color: #f0f4f8;
        color: #2d3748;
        font-style: italic;
    }}
    code {{
        background-color: #f0f0f0;
        padding: 2px 6px;
        border-radius: 3px;
        font-size: 13px;
    }}
    hr {{
        border: none;
        border-top: 1px solid #e0e0e0;
        margin: 24px 0;
    }}
    ul, ol {{
        margin: 8px 0;
        padding-left: 24px;
    }}
    li {{
        margin-bottom: 4px;
    }}
    em {{
        color: #666;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

    HTML(string=styled_html).write_pdf(output_path)
    return os.path.abspath(output_path)


# ── DOCX Export ──────────────────────────────────────────────────────────────

def export_docx(report: FinalReport, output_path: str) -> str:
    """
    Convert the full markdown report to a ``.docx`` Word document.

    Requires ``python-docx`` and ``markdown2``::

        pip install python-docx markdown2

    Parameters
    ----------
    report:
        A FinalReport with ``full_markdown`` populated.
    output_path:
        Destination file path (e.g. ``reports/my_report.docx``).

    Returns
    -------
    str
        The absolute path of the written file.

    Raises
    ------
    ImportError
        If required libraries are not installed.
    """
    try:
        from docx import Document
        from docx.shared import Inches, Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        raise ImportError(
            "DOCX export requires 'python-docx'. Install with: pip install python-docx"
        )

    _ensure_dir(output_path)

    doc = Document()

    # Style the document
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)

    # Process the markdown line by line (lightweight parser)
    lines = report.full_markdown.split("\n")
    i = 0
    in_table = False
    table_rows: list[list[str]] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip empty lines
        if not stripped:
            if in_table and table_rows:
                _add_table_to_doc(doc, table_rows)
                table_rows = []
                in_table = False
            i += 1
            continue

        # Horizontal rule
        if stripped.startswith("---") and len(stripped.replace("-", "")) == 0:
            if in_table and table_rows:
                _add_table_to_doc(doc, table_rows)
                table_rows = []
                in_table = False
            doc.add_paragraph("").paragraph_format.space_after = Pt(6)
            i += 1
            continue

        # Table rows
        if stripped.startswith("|") and stripped.endswith("|"):
            # Skip separator rows (|---|---|)
            content = stripped[1:-1]
            cells = [c.strip() for c in content.split("|")]
            if all(set(c) <= set("-: ") for c in cells if c):
                i += 1
                continue
            in_table = True
            table_rows.append(cells)
            i += 1
            continue

        # Flush any pending table
        if in_table and table_rows:
            _add_table_to_doc(doc, table_rows)
            table_rows = []
            in_table = False

        # Headers
        if stripped.startswith("# "):
            doc.add_heading(stripped[2:], level=0)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=2)
        # Blockquotes
        elif stripped.startswith("> "):
            p = doc.add_paragraph()
            p.style = doc.styles["Intense Quote"] if "Intense Quote" in doc.styles else doc.styles["Quote"]
            _add_formatted_text(p, stripped[2:])
        # Bullet points
        elif stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_text(p, stripped[2:])
        # Numbered lists
        elif len(stripped) > 2 and stripped[0].isdigit() and stripped[1] in (".", ")"):
            p = doc.add_paragraph(style="List Number")
            _add_formatted_text(p, stripped[stripped.index(" ") + 1:])
        # Regular paragraph
        elif stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
            # Italic metadata line
            p = doc.add_paragraph()
            run = p.add_run(stripped.strip("*"))
            run.italic = True
            run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        else:
            p = doc.add_paragraph()
            _add_formatted_text(p, stripped)

        i += 1

    # Flush remaining table
    if table_rows:
        _add_table_to_doc(doc, table_rows)

    doc.save(output_path)
    return os.path.abspath(output_path)


def _add_formatted_text(paragraph, text: str) -> None:
    """Parse inline markdown (**bold**, *italic*) and add formatted runs."""
    import re

    # Split on bold and italic markers
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            paragraph.add_run(part)


def _add_table_to_doc(doc, rows: list[list[str]]) -> None:
    """Add a formatted table to the Word document."""
    from docx.shared import Pt, RGBColor

    if not rows:
        return

    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"

    for i, row in enumerate(rows):
        for j, cell_text in enumerate(row):
            if j < n_cols:
                cell = table.cell(i, j)
                cell.text = cell_text
                # Bold the header row
                if i == 0:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.bold = True
