"""Turn OCR lines into a readable Word document: headings, centred titles, paragraphs and real tables.

Input is what ocr.ocr_lines_detailed returns (lines with y-box, text, confidence and word x-positions).
No new OCR happens here: this only decides how the recognised text is laid out.
"""
import io
import statistics

LATIN_FONT = "Calibri"
BENGALI_FONT = "Nirmala UI"        # ships with Windows; Word falls back automatically elsewhere


# ---------- layout analysis ----------
def _cells(line, gap_factor=0.9):
    """Split a line into cells wherever the horizontal gap is large compared with the line height."""
    words = sorted(line.get("words") or [], key=lambda w: w["x0"])
    h = max(1, line["box"][1] - line["box"][0])
    if not words:
        return [{"t": line["text"], "x0": 0.0, "x1": 0.0, "words": []}]
    cells = [{"t": words[0]["t"], "x0": words[0]["x0"], "x1": words[0]["x1"], "words": [words[0]]}]
    for w in words[1:]:
        if w["x0"] - cells[-1]["x1"] > gap_factor * h:
            cells.append({"t": w["t"], "x0": w["x0"], "x1": w["x1"], "words": [w]})
        else:
            cells[-1]["t"] += " " + w["t"]
            cells[-1]["x1"] = w["x1"]
            cells[-1]["words"].append(w)
    return cells


def _columns(rows, tol):
    """Column start positions shared by many rows (1-D clustering of cell x0)."""
    xs = sorted(c["x0"] for r in rows for c in r)
    groups = [[xs[0]]]
    for x in xs[1:]:
        if x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    need = max(2, int(0.4 * len(rows)))
    return [statistics.mean(g) for g in groups if len(g) >= need]


def analyse(lines, page_w):
    """Return a list of blocks: {"type": "heading"|"para"|"table", ...}."""
    lines = [l for l in lines if l["text"].strip()]
    if not lines:
        return []
    heights = [l["box"][1] - l["box"][0] for l in lines]
    med_h = statistics.median(heights)
    cells = [_cells(l) for l in lines]
    right_edge = max((l["words"][-1]["x1"] for l in lines if l.get("words")), default=page_w)
    blocks, i, n = [], 0, len(lines)
    while i < n:
        # a run of consecutive multi-cell lines that share column positions is a table
        j = i
        while j < n and len(cells[j]) >= 2:
            j += 1
        k0, k1 = i, j
        while k0 < k1 and len(cells[k0]) < 3:      # "Student: ...   Born: ..." lines above the table stay text
            k0 += 1
        while k1 > k0 and len(cells[k1 - 1]) < 3:
            k1 -= 1
        if k0 > i:                                  # let the lines before the table be handled as text first
            j = k0
        elif k1 - k0 >= 3:
            rows = cells[k0:k1]
            cols = _columns(rows, tol=0.03 * page_w)
            if len(cols) >= 3:
                grid = []
                for r in rows:
                    row = [""] * len(cols)
                    for c in r:
                        for w in (c["words"] or [c]):
                            k = max([q for q, x in enumerate(cols) if x <= w["x0"] + 0.03 * page_w] or [0])
                            row[k] = (row[k] + " " + w["t"]).strip()
                    grid.append(row)
                blocks.append({"type": "table", "rows": grid,
                               "low": [lines[q]["low_conf"] for q in range(k0, k1)]})
                i = k1
                continue
        l, h = lines[i], heights[i]
        words = l.get("words") or []
        x0 = words[0]["x0"] if words else 0
        x1 = words[-1]["x1"] if words else page_w
        centred = abs((x0 + x1) / 2 - page_w / 2) < 0.06 * page_w and (x1 - x0) < 0.8 * page_w
        big = h > 1.3 * med_h and len(l["text"]) < 90
        caps_title = centred and len(l["text"]) < 60 and l["text"].isupper()
        if big or caps_title:
            blocks.append({"type": "heading", "level": 1 if h > 1.6 * med_h else 2, "text": l["text"],
                           "centred": centred, "low": l["low_conf"]})
        else:
            # a "form" line with several cells keeps its spacing; a full-width line continues into the next one
            text = "    ".join(c["t"] for c in cells[i]) if len(cells[i]) > 1 else l["text"]
            prev = blocks[-1] if blocks else None
            wrapped = (prev and prev["type"] == "para" and prev["full"] and not centred and len(cells[i]) == 1
                       and abs(x0 - prev["x0"]) < 0.04 * page_w
                       and (l["box"][0] - prev["y1"]) < 0.9 * med_h)
            if wrapped:
                prev["text"] += " " + text
                prev["full"] = x1 >= 0.9 * right_edge
                prev["y1"] = l["box"][1]
                prev["low"] = prev["low"] or l["low_conf"]
            else:
                blocks.append({"type": "para", "text": text, "centred": centred, "x0": x0,
                               "y1": l["box"][1], "full": x1 >= 0.9 * right_edge and len(cells[i]) == 1,
                               "low": l["low_conf"]})
        i += 1
    return blocks


# ---------- Word writer ----------
def _set_fonts(style_or_run):
    from docx.oxml.ns import qn
    el = style_or_run.element.get_or_add_rPr() if hasattr(style_or_run.element, "get_or_add_rPr") else style_or_run.element.rPr
    rf = el.find(qn("w:rFonts"))
    if rf is None:
        from docx.oxml import OxmlElement
        rf = OxmlElement("w:rFonts"); el.append(rf)
    for a in ("w:ascii", "w:hAnsi"):
        rf.set(qn(a), LATIN_FONT)
    rf.set(qn("w:cs"), BENGALI_FONT)       # Bengali is a complex script: Word picks this font for those glyphs


def to_docx(lines, page_w, mark_uncertain=True, title=None):
    """Build the .docx and return its bytes. Low-confidence text is highlighted yellow so it gets checked."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
    from docx.shared import Pt, Cm

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    _set_fonts(normal)
    for name, size in (("Heading 1", 20), ("Heading 2", 15)):
        st = doc.styles[name]
        st.font.size = Pt(size); st.font.bold = True
        from docx.shared import RGBColor
        st.font.color.rgb = RGBColor(0x1F, 0x2A, 0x37)
        _set_fonts(st)

    def add_run(par, text, low=False, bold=False):
        r = par.add_run(text)
        r.bold = bold
        if low and mark_uncertain:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return r

    blocks = analyse(lines, page_w)
    for b in blocks:
        if b["type"] == "heading":
            p = doc.add_heading(level=b["level"])
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if b["centred"] else WD_ALIGN_PARAGRAPH.LEFT
            r = add_run(p, b["text"], b["low"], bold=True)
            r.font.size = Pt(20 if b["level"] == 1 else 14)
            p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(6)
        elif b["type"] == "para":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if b["centred"] else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(4)
            add_run(p, b["text"], b["low"])
        else:
            rows = b["rows"]
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(rows):
                for ci, txt in enumerate(row):
                    cell = t.cell(ri, ci)
                    par = cell.paragraphs[0]
                    add_run(par, txt, b["low"][ri], bold=(ri == 0))
                    par.paragraph_format.space_after = Pt(2)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
    if not blocks:
        doc.add_paragraph("(no text found)")
    if mark_uncertain and any(l.get("low_conf") for l in lines):
        note = doc.add_paragraph()
        r = note.add_run("Yellow = low OCR confidence, please check against the original.")
        r.italic = True; r.font.size = Pt(9)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
