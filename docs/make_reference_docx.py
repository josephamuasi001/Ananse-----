"""Create docs/reference.docx: the Word style used by build_submission.py
(compact fonts and margins so the report fits the handbook's 10-14 pages)."""
from pathlib import Path

import subprocess

import pypandoc
from docx import Document
from docx.shared import Cm, Pt

OUT = Path(__file__).resolve().parent / "reference.docx"
pandoc = pypandoc.get_pandoc_path()
OUT.write_bytes(subprocess.run([pandoc, "--print-default-data-file", "reference.docx"],
                               capture_output=True, check=True).stdout)

doc = Document(OUT)
for section in doc.sections:
    section.left_margin = section.right_margin = Cm(2.0)
    section.top_margin = section.bottom_margin = Cm(1.8)
sizes = {"Normal": 10.5, "Body Text": 10.5, "First Paragraph": 10.5, "Compact": 9,
         "Title": 18, "Subtitle": 12, "Author": 10.5, "Date": 10.5,
         "Heading 1": 14, "Heading 2": 12, "Heading 3": 11, "Caption": 9,
         "Table Caption": 9.5, "Image Caption": 9, "Bibliography": 10, "Block Text": 10}
for style in doc.styles:
    name = getattr(style, "name", "")
    if name in sizes and hasattr(style, "font"):
        style.font.size = Pt(sizes[name])
        pf = style.paragraph_format
        if name.startswith("Heading"):
            pf.space_before, pf.space_after = Pt(9), Pt(3)
        elif name in ("Body Text", "First Paragraph", "Normal"):
            pf.space_before, pf.space_after = Pt(0), Pt(5)
            pf.line_spacing = 1.05
        elif name == "Compact":
            pf.space_before, pf.space_after = Pt(0), Pt(0)
doc.save(OUT)
print("wrote", OUT)
