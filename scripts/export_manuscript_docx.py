#!/usr/bin/env python3
"""Export M7_manuscript_polished_en.md to a publication-styled Word (.docx) preview.

Pipeline:
1. Preprocess M7_manuscript_polished_en.md into Pandoc-ready Markdown (clean title/metadata,
   replace Fig 1-6 anchor blockquotes with figure placeholders, normalize scientific notation).
2. Convert Markdown -> intermediate .docx via Pandoc so all LaTeX inline/display math
   becomes native editable Microsoft Word OMML equations.
3. Post-process with python-docx: A4 layout, Times New Roman typography, running header &
   page numbers, academic three-line tables with repeat headers, embedded 600 DPI figures
   (Fig 1-Fig 6) with keep-with-next captions, and subtle highlighting for [AUTHOR_INPUT_NEEDED].
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[1]
SRC_MD = WORKSPACE / "manuscript" / "M7_manuscript_polished_en.md"
FIG_DIR = WORKSPACE / "outputs" / "figures"
OUT_DOCX = WORKSPACE / "manuscript" / "M7_EdgePolyp_MTL_preview.docx"
TMP_MD = WORKSPACE / "manuscript" / "_tmp_m7_pandoc.md"
TMP_DOCX = WORKSPACE / "manuscript" / "_tmp_m7_pandoc.docx"

FIGURE_MAP = {
    1: FIG_DIR / "fig1_system_overview.png",
    2: FIG_DIR / "fig2_lbadd_module.png",
    3: FIG_DIR / "fig3_pareto_efficiency.png",
    4: FIG_DIR / "fig4_ablation_negative_transfer.png",
    5: FIG_DIR / "fig5_roc_calibration_cm.png",
    6: FIG_DIR / "fig6_qualitative_panel.png",
}


def preprocess_markdown(raw_text: str) -> tuple[str, dict[int, str]]:
    """Prepare Markdown for Pandoc and extract clean figure captions."""
    lines = raw_text.splitlines()
    out_lines: list[str] = []
    fig_captions: dict[int, str] = {}

    for line in lines:
        # Skip internal draft status blockquote banner (put in Word header instead)
        if line.startswith("> **Draft Status"):
            continue
        # Skip horizontal rules (not used in SCI Word manuscripts)
        if line.strip() == "---":
            continue

        # Match figure anchor blockquotes: > **Fig N (...)**: *Caption*
        m_fig = re.match(r"^>\s*\*\*Fig\s+(\d+)\s*\([^)]*\)\*\*:\s*\*(.+)\*\s*$", line.strip())
        if m_fig:
            fig_num = int(m_fig.group(1))
            caption_text = m_fig.group(2).strip()
            fig_captions[fig_num] = caption_text
            out_lines.append(f"@@FIGURE_SLOT_{fig_num}@@")
            continue

        out_lines.append(line)

    text = "\n".join(out_lines) + "\n"
    return text, fig_captions


def run_pandoc(md_path: Path, docx_path: Path) -> None:
    cmd = [
        "pandoc",
        str(md_path),
        "-f",
        "markdown+tex_math_dollars+pipe_tables+strikeout+superscript+subscript",
        "-t",
        "docx",
        "-o",
        str(docx_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Pandoc failed ({res.returncode}): {res.stderr}")


def set_cell_margins(cell, top=45, bottom=45, left=55, right=55) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_three_line_borders(table) -> None:
    """Apply academic three-line table borders (top 1.5pt, header bottom 0.75pt, bottom 1.5pt)."""
    tblPr = table._tbl.tblPr
    old_borders = tblPr.find(qn("w:tblBorders"))
    if old_borders is not None:
        tblPr.remove(old_borders)

    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1F2937"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1F2937"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(tblBorders)

    if len(table.rows) > 0:
        # Header row: repeat on page break + bottom 0.75pt rule + light gray fill
        hdr_row = table.rows[0]
        trPr = hdr_row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:tblHeader"))
        trPr.append(OxmlElement("w:cantSplit"))
        for cell in hdr_row.cells:
            set_cell_shading(cell, "F3F4F6")
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="374151"/>'
                '</w:tcBorders>'
            )
            tcPr.append(tcBorders)

    for r_idx in range(1, len(table.rows)):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        # Subtle zebra shading on alternate rows for readability in wide tables
        if r_idx % 2 == 0:
            for cell in row.cells:
                set_cell_shading(cell, "FAFAFA")


def add_page_number_to_run(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def set_run_font(run, font_name: str = "Times New Roman", size_pt: float | None = None, bold: bool | None = None, italic: bool | None = None, color_rgb: RGBColor | None = None) -> None:
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), "SimSun")
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = color_rgb


def highlight_author_placeholders(paragraph) -> None:
    """Highlight [AUTHOR_INPUT_NEEDED: ...] runs in amber/red for quick author visibility."""
    for run in paragraph.runs:
        if "AUTHOR_INPUT_NEEDED" in run.text:
            run.font.color.rgb = RGBColor(0x9A, 0x34, 0x12)
            rPr = run._r.get_or_add_rPr()
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="FEF3C7"/>')
            rPr.append(shd)


def insert_figure_at_paragraph(doc: Document, placeholder_p, fig_num: int, caption_text: str) -> None:
    """Replace @@FIGURE_SLOT_N@@ paragraph with centered figure image + formatted caption."""
    img_path = FIGURE_MAP[fig_num]
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure file: {img_path}")

    with Image.open(img_path) as im:
        w_px, h_px = im.size

    # Fit cleanly inside A4 usable area (width <= 6.4 in, height <= 7.2 in for portrait Fig 6)
    max_w_in = 6.45
    max_h_in = 7.15
    aspect = w_px / h_px
    target_w = max_w_in
    target_h = target_w / aspect
    if target_h > max_h_in:
        target_h = max_h_in
        target_w = target_h * aspect

    # Clear placeholder text and insert image into this paragraph
    placeholder_p.text = ""
    placeholder_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    placeholder_p.paragraph_format.space_before = Pt(8)
    placeholder_p.paragraph_format.space_after = Pt(4)
    placeholder_p.paragraph_format.keep_with_next = True
    img_run = placeholder_p.add_run()
    img_run.add_picture(str(img_path), width=Inches(target_w))

    # Insert caption paragraph immediately after the image paragraph
    cap_p = OxmlElement("w:p")
    placeholder_p._p.addnext(cap_p)
    from docx.text.paragraph import Paragraph

    caption_para = Paragraph(cap_p, placeholder_p._parent)
    caption_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    caption_para.paragraph_format.space_before = Pt(2)
    caption_para.paragraph_format.space_after = Pt(10)
    caption_para.paragraph_format.line_spacing = 1.12
    caption_para.paragraph_format.left_indent = Inches(0.15)
    caption_para.paragraph_format.right_indent = Inches(0.15)

    r_prefix = caption_para.add_run(f"Fig. {fig_num}. ")
    set_run_font(r_prefix, size_pt=9.5, bold=True, color_rgb=RGBColor(0x11, 0x18, 0x27))

    # Strip inline backticks from caption text for clean print formatting
    clean_caption = caption_text.replace("`", "")
    r_body = caption_para.add_run(clean_caption)
    set_run_font(r_body, size_pt=9.5, italic=False, color_rgb=RGBColor(0x1F, 0x29, 0x37))


def style_document(docx_path: Path, out_path: Path, fig_captions: dict[int, str]) -> dict:
    doc = Document(str(docx_path))

    # Page setup: A4, 20 mm margins (gives 170 mm / 6.69 in usable width for wide tables)
    for section in doc.sections:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Mm(22)
        section.bottom_margin = Mm(22)
        section.left_margin = Mm(20)
        section.right_margin = Mm(20)
        section.different_first_page_header_footer = True

        # Running header (pages 2+)
        hdr = section.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("EdgePolyp-MTL: Lightweight Boundary-Aware Multi-Task Polyp Analysis (Manuscript Preview)")
        set_run_font(hr, size_pt=8.5, italic=True, color_rgb=RGBColor(0x6B, 0x72, 0x80))

        # Running footer with page number (pages 2+)
        ftr = section.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Page ")
        set_run_font(fr, size_pt=9.0, color_rgb=RGBColor(0x4B, 0x55, 0x63))
        fr_num = fp.add_run()
        set_run_font(fr_num, size_pt=9.0, color_rgb=RGBColor(0x4B, 0x55, 0x63))
        add_page_number_to_run(fr_num)

        # First-page subtle preview footer
        fp1 = section.first_page_footer.paragraphs[0]
        fp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp1.add_run("M7 Preview Manuscript | Page 1")
        set_run_font(fr1, size_pt=8.5, italic=True, color_rgb=RGBColor(0x6B, 0x72, 0x80))

    # Base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    embedded_figs = []
    in_references = False

    # Iterate over snapshot of paragraphs (since figure insertion adds caption paragraphs)
    for p in list(doc.paragraphs):
        txt = p.text.strip()
        style_name = p.style.name if p.style else ""

        # Replace figure slot markers
        m_slot = re.match(r"^@@FIGURE_SLOT_(\d+)@@$", txt)
        if m_slot:
            fig_num = int(m_slot.group(1))
            insert_figure_at_paragraph(doc, p, fig_num, fig_captions.get(fig_num, ""))
            embedded_figs.append(fig_num)
            continue

        if txt == "References":
            in_references = True

        # Style Title (Heading 1 from `# Title`)
        if style_name == "Heading 1":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.2
            for r in p.runs:
                set_run_font(r, size_pt=14.5, bold=True, color_rgb=RGBColor(0x0F, 0x17, 0x2A))
            continue

        # Section Headings (Heading 2 from `## ...`)
        if style_name == "Heading 2":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                set_run_font(r, size_pt=12.0, bold=True, color_rgb=RGBColor(0x0F, 0x17, 0x2A))
            continue

        # Subsection Headings (Heading 3 from `### ...`)
        if style_name == "Heading 3":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                set_run_font(r, size_pt=10.8, bold=True, color_rgb=RGBColor(0x1E, 0x29, 0x3B))
            continue

        # Authors line right below title
        if txt.startswith("Authors:"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                set_run_font(r, size_pt=10.0, color_rgb=RGBColor(0x37, 0x41, 0x51))
            highlight_author_placeholders(p)
            continue

        # Table title lines (**Table N. ...**)
        if re.match(r"^Table\s+\d+\.", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                set_run_font(r, size_pt=9.5, bold=True, color_rgb=RGBColor(0x11, 0x18, 0x27))
            continue

        # Table footnotes (italic paragraphs immediately following tables)
        if txt.startswith("Bold marks the best") or txt.startswith("For M1 (352") or txt.startswith("The complete 48-row"):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.08
            for r in p.runs:
                set_run_font(r, size_pt=8.5, italic=True, color_rgb=RGBColor(0x37, 0x41, 0x51))
            continue

        # References list
        if in_references:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.08
            for r in p.runs:
                set_run_font(r, size_pt=9.5, color_rgb=RGBColor(0x11, 0x18, 0x27))
            highlight_author_placeholders(p)
            continue

        # Regular body paragraphs
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        for r in p.runs:
            # Keep monospace for inline code tokens that have VerbatimChar style
            if r.style and r.style.name == "Verbatim Char":
                set_run_font(r, font_name="Consolas", size_pt=9.2, color_rgb=RGBColor(0x1E, 0x29, 0x3B))
            else:
                set_run_font(r, font_name="Times New Roman", size_pt=10.5, color_rgb=RGBColor(0x11, 0x18, 0x27))
        highlight_author_placeholders(p)

    # Style all tables as crisp three-line academic tables
    for t_idx, table in enumerate(doc.tables):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        set_table_three_line_borders(table)
        num_cols = len(table.columns)
        # Use compact 7.5pt for 10-12 column tables, 8.2pt for narrower Table 4
        cell_font_pt = 7.5 if num_cols >= 10 else 8.2
        pad_lr = 35 if num_cols >= 10 else 55
        for r_idx, row in enumerate(table.rows):
            for c_idx, cell in enumerate(row.cells):
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, top=40, bottom=40, left=pad_lr, right=pad_lr)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.05
                    if r_idx == 0:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                    else:
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        set_run_font(
                            r,
                            font_name="Times New Roman",
                            size_pt=cell_font_pt,
                            bold=True if r_idx == 0 else r.bold,
                            color_rgb=RGBColor(0x11, 0x18, 0x27),
                        )

    doc.save(str(out_path))

    # Collect verification summary
    omml_count = len(doc.element.xpath(".//*[local-name()='oMath']"))
    inline_shapes = len(doc.inline_shapes)
    return {
        "output_docx": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "embedded_figures": sorted(embedded_figs),
        "inline_shapes": inline_shapes,
        "omml_math_elements": omml_count,
    }


def main() -> int:
    raw_text = SRC_MD.read_text(encoding="utf-8")
    clean_md, fig_captions = preprocess_markdown(raw_text)
    TMP_MD.write_text(clean_md, encoding="utf-8")
    try:
        run_pandoc(TMP_MD, TMP_DOCX)
        summary = style_document(TMP_DOCX, OUT_DOCX, fig_captions)
    finally:
        for tmp in (TMP_MD, TMP_DOCX):
            if tmp.exists():
                tmp.unlink()
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
