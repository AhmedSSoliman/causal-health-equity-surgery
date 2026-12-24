"""Replace the PNG figures inside Word files with native, editable Word objects.

Every figure is rebuilt from the committed analysis outputs (same sources as
make_paper_figures.py). Charts become native Word charts with an embedded Excel
workbook (right-click > Edit Data works); the heatmaps become editable groups of
shapes. Images are matched to figures by their byte hash, so the script works on
any .docx built by pandoc or python-docx from the files in outputs/figures/.

Usage:
    python causal_sfm/word_native_figures.py file1.docx [file2.docx ...]
"""
import csv
import hashlib
import io
import json
import os
import sys
from xml.sax.saxutils import escape

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.part import Part
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from openpyxl import Workbook

HERE = os.path.dirname(os.path.abspath(__file__))
# CAUSAL_SFM_FIG_DATA points the figures at another results folder (e.g. a preliminary one).
OUT_BASE = os.environ.get("CAUSAL_SFM_FIG_DATA") or os.path.join(HERE, "outputs")
FIG_DIR = os.path.join(HERE, "outputs", "figures")

NAVY, CRIMSON, TEAL, AMBER, GREY = "003087", "A6192E", "008577", "E8A33D", "6B7280"
WHITE_GRP, MIN_GRP = "4C72B0", "DD8452"
COMP_COLORS = {"TV": GREY, "DE": NAVY, "-IE": AMBER, "-CE": TEAL}
COMP_NAMES = {"TV": "TV", "DE": "DE", "-IE": "−IE", "-CE": "−CE"}

EMU = 914400
FULL_W = 6.3
HALF_W = 3.1

NSDECL = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"'
)
CT_CHART = "application/vnd.openxmlformats-officedocument.drawingml.chart+xml"
CT_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

OUTCOME_LABELS = {
    "mortality": "Mortality",
    "icu_postop": "ICU post-op",
    "icu_readmit_30d": "ICU readmit 30d",
    "icu_any_30d": "any ICU 30d",
    "aki_postop": "AKI surg-disch",
    "aki_postop_adm": "AKI adm-disch",
    "aki_kdigo": "AKI KDIGO",
}
FEATURE_LABELS = {
    "age_z": "Age", "age": "Age", "sex_male": "Male sex", "cci": "CCI",
    "sofa_miss": "No SOFA score", "aps_apache": "APACHE IV APS",
    "sofa_periop": "SOFA (periop)", "sofa_24h": "SOFA (24h)",
    "svi_theme1_miss": "SVI missing", "ses_svi_theme1": "SVI Theme 1",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _json(cohort):
    with open(os.path.join(OUT_BASE, cohort, "results.json")) as f:
        return json.load(f)


def _ci(outcome, comp):
    """CI bounds, or None when the estimate has no CI yet (no error bar is drawn)."""
    return tuple(outcome["ci"][comp]) if outcome.get("ci") else None


def _have(*parts):
    return os.path.exists(os.path.join(OUT_BASE, *parts))


def _csv(*parts):
    with open(os.path.join(OUT_BASE, *parts)) as f:
        return list(csv.DictReader(f))


def _feature_label(f):
    if f in FEATURE_LABELS:
        return FEATURE_LABELS[f]
    if f.startswith("admissio_"):
        return "Admission: " + f.split("_", 1)[1]
    if f.startswith("drg_grou_"):
        return "DRG: " + f.split("_", 2)[2]
    return f


# ---------------------------------------------------------------------------
# Chart XML (DrawingML) builders
# ---------------------------------------------------------------------------
def _fill(color, alpha=None):
    if color is None:
        return "<a:noFill/>"
    a = f'<a:alpha val="{alpha}"/>' if alpha else ""
    return f'<a:solidFill><a:srgbClr val="{color}">{a}</a:srgbClr></a:solidFill>'


def _txpr(sz=800, color="333333", bold=False, rot=None):
    r = f' rot="{rot}" vert="horz"' if rot is not None else ""
    return (f'<c:txPr><a:bodyPr{r}/><a:lstStyle/><a:p><a:pPr>'
            f'<a:defRPr sz="{sz}" b="{int(bold)}">{_fill(color)}'
            f'<a:latin typeface="Calibri"/><a:cs typeface="Calibri"/></a:defRPr>'
            f'</a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr>')


def _title(text, sz=1000, color=NAVY, rot=None):
    r = f' rot="{rot}" vert="horz"' if rot is not None else ""
    return (f'<c:title><c:tx><c:rich><a:bodyPr{r}/><a:lstStyle/><a:p><a:pPr>'
            f'<a:defRPr sz="{sz}" b="1"/></a:pPr><a:r><a:rPr lang="en-US" sz="{sz}" b="1">'
            f'{_fill(color)}<a:latin typeface="Calibri"/></a:rPr><a:t>{escape(text)}</a:t>'
            f'</a:r></a:p></c:rich></c:tx><c:overlay val="0"/></c:title>')


def _col(i):
    return chr(ord("A") + i)


def _strcache(vals):
    pts = "".join(f'<c:pt idx="{i}"><c:v>{escape(str(v))}</c:v></c:pt>' for i, v in enumerate(vals))
    return f'<c:strCache><c:ptCount val="{len(vals)}"/>{pts}</c:strCache>'


def _numpts(vals):
    return f'<c:ptCount val="{len(vals)}"/>' + "".join(
        f'<c:pt idx="{i}"><c:v>{v!r}</c:v></c:pt>' for i, v in enumerate(vals) if v is not None)


def _ser(kind, idx, s, cats):
    n = len(cats)
    col = _col(idx + 1)
    out = [f'<c:ser><c:idx val="{idx}"/><c:order val="{idx}"/>',
           f'<c:tx><c:strRef><c:f>Sheet1!${col}$1</c:f>{_strcache([s["name"]])}</c:strRef></c:tx>']
    if kind == "bar":
        out.append(f'<c:spPr>{_fill(s["color"])}<a:ln><a:noFill/></a:ln></c:spPr><c:invertIfNegative val="0"/>')
    elif kind == "area":
        out.append(f'<c:spPr>{_fill(s["color"], s.get("alpha"))}<a:ln><a:noFill/></a:ln></c:spPr>')
    else:  # line
        if s.get("line"):
            out.append(f'<c:spPr><a:ln w="19050" cap="rnd">{_fill(s["color"])}'
                       f'<a:prstDash val="{s.get("dash", "solid")}"/><a:round/></a:ln></c:spPr>')
        else:
            out.append('<c:spPr><a:ln w="28575"><a:noFill/></a:ln></c:spPr>')
        if s.get("marker"):
            out.append(f'<c:marker><c:symbol val="{s.get("symbol", "circle")}"/><c:size val="{s.get("size", 7)}"/>'
                       f'<c:spPr>{_fill(s["color"])}<a:ln w="6350">{_fill("1F1F1F")}</a:ln></c:spPr></c:marker>')
        else:
            out.append('<c:marker><c:symbol val="none"/></c:marker>')
    for pi, pc in (s.get("point_colors") or {}).items():
        out.append(f'<c:dPt><c:idx val="{pi}"/><c:invertIfNegative val="0"/><c:bubble3D val="0"/>'
                   f'<c:spPr>{_fill(pc)}<a:ln><a:noFill/></a:ln></c:spPr></c:dPt>')
    if s.get("labels"):
        pos = s.get("label_pos", "outEnd" if kind == "bar" else "r")
        out.append(f'<c:dLbls><c:numFmt formatCode="{escape(s["labels"])}" sourceLinked="0"/>'
                   f'<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>{_txpr(700)}'
                   f'<c:dLblPos val="{pos}"/><c:showLegendKey val="0"/><c:showVal val="1"/>'
                   f'<c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="0"/>'
                   f'<c:showBubbleSize val="0"/></c:dLbls>')
    if s.get("ci"):
        plus = [None if ci is None else round(ci[1] - v, 6) for v, ci in zip(s["values"], s["ci"])]
        minus = [None if ci is None else round(v - ci[0], 6) for v, ci in zip(s["values"], s["ci"])]
        lit = lambda xs: f'<c:numLit><c:formatCode>General</c:formatCode>{_numpts(xs)}</c:numLit>'
        err_dir = '<c:errDir val="y"/>' if kind == "line" else ""
        out.append(f'<c:errBars>{err_dir}<c:errBarType val="both"/><c:errValType val="cust"/>'
                   f'<c:noEndCap val="0"/><c:plus>{lit(plus)}</c:plus><c:minus>{lit(minus)}</c:minus>'
                   f'<c:spPr><a:ln w="9525">{_fill("1F1F1F")}</a:ln></c:spPr></c:errBars>')
    out.append(f'<c:cat><c:strRef><c:f>Sheet1!$A$2:$A${n + 1}</c:f>{_strcache(cats)}</c:strRef></c:cat>')
    out.append(f'<c:val><c:numRef><c:f>Sheet1!${col}$2:${col}${n + 1}</c:f>'
               f'<c:numCache><c:formatCode>General</c:formatCode>{_numpts(s["values"])}</c:numCache></c:numRef></c:val>')
    if kind == "line":
        out.append('<c:smooth val="0"/>')
    out.append("</c:ser>")
    return "".join(out)


def chart_xml(spec, ext_rid):
    """spec keys: cats, groups[(kind, [series])], title, bar_dir, gap, cat_title,
    val_title, val_min, val_max, val_fmt, log_base, cat_cross, cat_reverse,
    cat_rot, legend, hide_legend."""
    cats = spec["cats"]
    a1, a2 = 50010, 50020
    plot, idx = [], 0
    for kind, series in spec["groups"]:
        sers = ""
        for s in series:
            sers += _ser(kind, idx, s, cats)
            idx += 1
        axids = f'<c:axId val="{a1}"/><c:axId val="{a2}"/>'
        if kind == "bar":
            plot.append(f'<c:barChart><c:barDir val="{spec.get("bar_dir", "col")}"/><c:grouping val="clustered"/>'
                        f'<c:varyColors val="0"/>{sers}<c:gapWidth val="{spec.get("gap", 80)}"/>'
                        f'<c:overlap val="{spec.get("overlap", -5)}"/>{axids}</c:barChart>')
        elif kind == "area":
            plot.append(f'<c:areaChart><c:grouping val="stacked"/><c:varyColors val="0"/>{sers}{axids}</c:areaChart>')
        else:
            plot.append(f'<c:lineChart><c:grouping val="standard"/><c:varyColors val="0"/>{sers}'
                        f'<c:marker val="1"/>{axids}</c:lineChart>')

    horiz = spec.get("bar_dir") == "bar"
    cat_pos, val_pos = ("l", "b") if horiz else ("b", "l")
    reverse = spec.get("cat_reverse", False)
    cat_cross = (f'<c:crossesAt val="{spec["cat_cross"]}"/>' if "cat_cross" in spec
                 else '<c:crosses val="autoZero"/>')
    cat_title = _title(spec["cat_title"], 850, "333333") if spec.get("cat_title") else ""
    cat_ax = (f'<c:catAx><c:axId val="{a1}"/><c:scaling><c:orientation val="{"maxMin" if reverse else "minMax"}"/>'
              f'</c:scaling><c:delete val="0"/><c:axPos val="{cat_pos}"/>{cat_title}'
              f'<c:numFmt formatCode="General" sourceLinked="0"/><c:majorTickMark val="none"/>'
              f'<c:minorTickMark val="none"/><c:tickLblPos val="low"/>'
              f'<c:spPr><a:ln w="9525">{_fill("404040")}</a:ln></c:spPr>{_txpr(750, rot=spec.get("cat_rot"))}'
              f'<c:crossAx val="{a2}"/>{cat_cross}<c:auto val="1"/><c:lblAlgn val="ctr"/>'
              f'<c:lblOffset val="100"/><c:noMultiLvlLbl val="0"/></c:catAx>')

    scal = ""
    if spec.get("log_base"):
        scal += f'<c:logBase val="{spec["log_base"]}"/>'
    scal += '<c:orientation val="minMax"/>'
    if "val_max" in spec:
        scal += f'<c:max val="{spec["val_max"]}"/>'
    if "val_min" in spec:
        scal += f'<c:min val="{spec["val_min"]}"/>'
    val_title = ""
    if spec.get("val_title"):
        val_title = _title(spec["val_title"], 850, "333333", None if horiz else -5400000)
    major = f'<c:majorUnit val="{spec["major_unit"]}"/>' if spec.get("major_unit") else ""
    val_ax = (f'<c:valAx><c:axId val="{a2}"/><c:scaling>{scal}</c:scaling><c:delete val="0"/>'
              f'<c:axPos val="{val_pos}"/><c:majorGridlines><c:spPr><a:ln w="6350">{_fill("E0E0E0")}'
              f'</a:ln></c:spPr></c:majorGridlines>{val_title}'
              f'<c:numFmt formatCode="{escape(spec.get("val_fmt", "General"))}" sourceLinked="0"/>'
              f'<c:majorTickMark val="out"/><c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/>'
              f'<c:spPr><a:ln w="9525">{_fill("404040")}</a:ln></c:spPr>{_txpr(750)}'
              f'<c:crossAx val="{a1}"/><c:crosses val="{"max" if reverse else "autoZero"}"/>'
              f'<c:crossBetween val="between"/>{major}</c:valAx>')

    legend = ""
    if spec.get("legend", True):
        hidden = "".join(f'<c:legendEntry><c:idx val="{i}"/><c:delete val="1"/></c:legendEntry>'
                         for i in spec.get("hide_legend", []))
        legend = (f'<c:legend><c:legendPos val="b"/>{hidden}<c:overlay val="0"/>{_txpr(800)}</c:legend>')

    title = _title(spec["title"]) if spec.get("title") else ""
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<c:date1904 val="0"/><c:lang val="en-US"/><c:roundedCorners val="0"/><c:chart>'
            f'{title}<c:autoTitleDeleted val="{0 if title else 1}"/><c:plotArea><c:layout/>'
            f'{"".join(plot)}{cat_ax}{val_ax}<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'
            f'</c:plotArea>{legend}<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart>'
            f'<c:spPr>{_fill("FFFFFF")}<a:ln><a:noFill/></a:ln></c:spPr>{_txpr(850)}'
            f'<c:externalData r:id="{ext_rid}"><c:autoUpdate val="0"/></c:externalData>'
            '</c:chartSpace>').encode("utf-8")


def chart_workbook(spec):
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    series = [s for _, ss in spec["groups"] for s in ss]
    ws.cell(1, 1, "Category")
    for j, s in enumerate(series):
        ws.cell(1, j + 2, s["name"])
    for i, c in enumerate(spec["cats"]):
        ws.cell(i + 2, 1, c)
        for j, s in enumerate(series):
            ws.cell(i + 2, j + 2, s["values"][i])
    col = len(series) + 3
    for s in series:
        if s.get("ci"):
            ws.cell(1, col, f"{s['name']} 95% CI low")
            ws.cell(1, col + 1, f"{s['name']} 95% CI high")
            for i, ci in enumerate(s["ci"]):
                if ci is None:
                    continue
                lo, hi = ci
                ws.cell(i + 2, col, lo)
                ws.cell(i + 2, col + 1, hi)
            col += 2
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Embedding into a .docx
# ---------------------------------------------------------------------------
class _Ids:
    def __init__(self, start):
        self.n = start

    def next(self):
        self.n += 1
        return self.n


def _chart_run(doc_part, spec, w_in, h_in, ids, name):
    pkg = doc_part.package
    chart_part = Part(pkg.next_partname("/word/charts/chart%d.xml"), CT_CHART, b"", pkg)
    rid = doc_part.relate_to(chart_part, RT.CHART)
    xlsx_part = Part(pkg.next_partname("/word/embeddings/Microsoft_Excel_Worksheet%d.xlsx"),
                     CT_XLSX, chart_workbook(spec), pkg)
    ext_rid = chart_part.relate_to(xlsx_part, RT.PACKAGE)
    chart_part._blob = chart_xml(spec, ext_rid)
    did = ids.next()
    return parse_xml(
        f'<w:r {NSDECL}><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{int(w_in * EMU)}" cy="{int(h_in * EMU)}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{did}" name="Chart {did}" descr="{escape(name)}"/><wp:cNvGraphicFramePr/>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        f'<c:chart r:id="{rid}"/></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def _diverging(v, vmax):
    """RdBu_r style: blue (negative) -> near white -> red (positive)."""
    lo, mid, hi = (0x21, 0x66, 0xAC), (0xF7, 0xF7, 0xF7), (0xB2, 0x18, 0x2B)
    t = max(-1.0, min(1.0, v / vmax))
    end = hi if t >= 0 else lo
    t = abs(t)
    return "".join(f"{int(round(m + (e - m) * t)):02X}" for m, e in zip(mid, end))


def _shape(ids, x, y, w, h, text="", fill=None, line=None, sz=16, bold=False,
           color="1F1F1F", align="center"):
    sid = ids.next()
    ln = f'<a:ln w="9525">{_fill(line)}</a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
    rpr = (f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
           f'{"<w:b/>" if bold else ""}<w:color w:val="{color}"/><w:sz w:val="{sz}"/></w:rPr>')
    para = (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
            f'<w:jc w:val="{align}"/></w:pPr><w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')
    return (f'<wps:wsp><wps:cNvPr id="{sid}" name="Shape {sid}"/><wps:cNvSpPr/><wps:spPr>'
            f'<a:xfrm><a:off x="{int(x)}" y="{int(y)}"/><a:ext cx="{int(w)}" cy="{int(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{_fill(fill)}{ln}</wps:spPr>'
            f'<wps:txbx><w:txbxContent>{para}</w:txbxContent></wps:txbx>'
            f'<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="18000" tIns="0" rIns="18000" bIns="0" '
            f'anchor="ctr" anchorCtr="0"><a:noAutofit/></wps:bodyPr></wps:wsp>')


def _heatmap_run(rows, title, ids, w_in=HALF_W):
    adm, strat = [], []
    for r in rows:
        adm += [r["admission_type"]] if r["admission_type"] not in adm else []
        strat += [r["age_stratum"]] if r["age_stratum"] not in strat else []
    strat.sort()  # a first row with missing strata must not set the column order
    val = {(r["admission_type"], r["age_stratum"]): float(r["DE_pp"]) for r in rows}
    vmax = max(abs(v) for v in val.values())

    E = EMU
    lab_w = 1.0 * E
    cell_w = (w_in * E - lab_w) / len(strat)
    title_h, head_h, cell_h, leg_h = 0.42 * E, 0.24 * E, 0.36 * E, 0.42 * E
    shapes = [_shape(ids, 0, 0, w_in * E, title_h, title, sz=17, bold=True, color=NAVY)]
    y0 = title_h
    for j, s in enumerate(strat):
        shapes.append(_shape(ids, lab_w + j * cell_w, y0, cell_w, head_h, s, sz=15, bold=True, color="404040"))
    y0 += head_h
    for i, a in enumerate(adm):
        y = y0 + i * cell_h
        shapes.append(_shape(ids, 0, y, lab_w, cell_h, a, sz=15, color="404040", align="right"))
        for j, s in enumerate(strat):
            v = val.get((a, s))
            if v is None:
                continue
            txt_col = "FFFFFF" if abs(v) > 0.6 * vmax else "1F1F1F"
            shapes.append(_shape(ids, lab_w + j * cell_w, y, cell_w, cell_h, f"{v:+.1f}",
                                 fill=_diverging(v, vmax), line="FFFFFF", sz=16, color=txt_col))
    y = y0 + len(adm) * cell_h + 0.1 * E
    steps = [-vmax, -vmax / 2, 0.0, vmax / 2, vmax]
    sw = (w_in * E - lab_w) / len(steps)
    shapes.append(_shape(ids, 0, y, lab_w, leg_h - 0.1 * E, "DE (pp) scale", sz=14, color="404040", align="right"))
    for k, v in enumerate(steps):
        txt_col = "FFFFFF" if abs(v) > 0.6 * vmax else "1F1F1F"
        shapes.append(_shape(ids, lab_w + k * sw, y, sw, leg_h - 0.12 * E, f"{v:+.1f}",
                             fill=_diverging(v, vmax), line="FFFFFF", sz=13, color=txt_col))
    total_h = y + leg_h
    W, H = int(w_in * E), int(total_h)
    did = ids.next()
    return parse_xml(
        f'<w:r {NSDECL}><mc:AlternateContent><mc:Choice Requires="wpg"><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{W}" cy="{H}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{did}" name="Heatmap {did}" descr="{escape(title)}"/><wp:cNvGraphicFramePr/>'
        f'<a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup">'
        f'<wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{W}" cy="{H}"/>'
        f'<a:chOff x="0" y="0"/><a:chExt cx="{W}" cy="{H}"/></a:xfrm></wpg:grpSpPr>'
        f'{"".join(shapes)}</wpg:wgp></a:graphicData></a:graphic></wp:inline></w:drawing>'
        f'</mc:Choice></mc:AlternateContent></w:r>')


# ---------------------------------------------------------------------------
# Figure definitions: each returns a list of paragraphs, each a list of runs
# ---------------------------------------------------------------------------
def fig1(part, ids):
    runs = []
    for cohort, key, mino in [("IDEALIST", "idealist", "AA"), ("MIMIC-IV", "mimic", "Black")]:
        cats, maj, mn = [], [], []
        for d in _csv(key, "descriptives.csv"):
            var = d["Variable"]
            if "%" not in var or not any(k in var.lower() for k in ["mortality", "icu", "aki"]):
                continue
            cats.append(var.replace(", %", "").replace("In-hospital mortality", "Mortality")
                        .replace("ICU post-op admission", "ICU post-op")
                        .replace("ICU readmission 30d", "ICU readmit 30d")
                        .replace("Any ICU stay within 30d of admission", "any ICU 30d")
                        .replace("AKI surgery-to-discharge", "AKI surg-disch")
                        .replace("AKI admission-to-discharge", "AKI adm-disch")
                        .replace("AKI (coarse KDIGO)", "AKI KDIGO"))
            maj.append(float(d["White"].rstrip("%")))
            mn.append(float(d[mino].rstrip("%")))
        spec = dict(cats=cats, title=cohort, val_title="Outcome rate (%)", val_min=0, val_fmt="0",
                    gap=60, groups=[("bar", [
                        dict(name="White", values=maj, color=WHITE_GRP, labels="0.0"),
                        dict(name=mino, values=mn, color=MIN_GRP, labels="0.0")])])
        runs.append(_chart_run(part, spec, HALF_W, 3.0, ids, f"Figure 1 {cohort}"))
    paras = [runs]
    if _have("eicu", "descriptives.csv"):
        d = {r["race_majority"]: r for r in _csv("eicu", "descriptives.csv")}
        rate = lambda g: [round(100 * float(d[g][k]), 2) for k in ("mortality", "readmit", "aki")]
        spec = dict(cats=["Mortality", "ICU readmit (same stay)", "AKI KDIGO"], title="eICU",
                    val_title="Outcome rate (%)", val_min=0, val_fmt="0", gap=60, groups=[("bar", [
                        dict(name="White", values=rate("1"), color=WHITE_GRP, labels="0.0"),
                        dict(name="AA", values=rate("0"), color=MIN_GRP, labels="0.0")])])
        paras.append([_chart_run(part, spec, HALF_W, 3.0, ids, "Figure 1 eICU")])
    return paras


def _decomp_cells():
    idj, mij = _json("idealist"), _json("mimic")
    cells = [("IDEALIST", k, idj["outcomes"][k]) for k in
             ["icu_postop", "icu_any_30d", "mortality", "aki_postop", "aki_postop_adm"]]
    cells += [("MIMIC-IV", k, mij["outcomes"][k]) for k in ["mortality", "icu_readmit_30d", "aki_kdigo"]]
    if _have("eicu", "results.json"):
        cells += [("eICU", k, o) for k, o in _json("eicu")["outcomes"].items()]
    return cells


def fig2(part, ids):
    cells = _decomp_cells()
    cats = [f"{c} {OUTCOME_LABELS[k]}" for c, k, _ in cells]
    series = [dict(name=COMP_NAMES[comp], color=COMP_COLORS[comp],
                   values=[round(o[comp], 4) for _, _, o in cells],
                   ci=[_ci(o, comp) for _, _, o in cells]) for comp in ["TV", "DE", "-IE", "-CE"]]
    spec = dict(cats=cats, val_title="Effect (pp), Majority − Minority", val_fmt="0.0",
                gap=55, overlap=0, groups=[("bar", series)])
    return [[_chart_run(part, spec, FULL_W, 3.9, ids, "Figure 2 SFM decomposition")]]


def fig3(part, ids):
    panels = [("idealist", "IDEALIST: ICU post-op DE (pp), age quartile"),
              ("mimic", "MIMIC-IV: mortality DE (pp), age group"),
              ("eicu", "eICU: mortality DE (pp), age group")]
    runs = [_heatmap_run(_csv(key, "heterogeneous_effects.csv"), title, ids)
            for key, title in panels if _have(key, "heterogeneous_effects.csv")]
    return [runs[i:i + 2] for i in range(0, len(runs), 2)]


def fig4(part, ids):
    runs = []
    for cohort, key, mino in [("IDEALIST", "idealist", "AA"), ("MIMIC-IV", "mimic", "Black"),
                              ("eICU", "eicu", "AA")]:
        if not _have(key, "tipping_over.csv"):
            continue
        rows = _csv(key, "tipping_over.csv")
        rr = [round(float(r["RR"]), 4) for r in rows]
        spec = dict(cats=[r["admission_type"] for r in rows], title=f"{cohort} ({mino} / White)",
                    bar_dir="bar", log_base=2, val_min=0.25, val_max=2, major_unit=2, val_fmt="0.00",
                    cat_cross=1, cat_reverse=True, gap=60, legend=False,
                    val_title="Risk ratio, log scale (1 = parity)",
                    groups=[("bar", [dict(name="Risk ratio", values=rr, color=NAVY, labels="0.00",
                                          point_colors={i: (CRIMSON if v > 1 else NAVY)
                                                        for i, v in enumerate(rr)})])])
        runs.append(_chart_run(part, spec, HALF_W, 2.6, ids, f"Figure 4 {cohort}"))
    return [runs[i:i + 2] for i in range(0, len(runs), 2)]


def fig5(part, ids):
    paras = []
    for cohort, key in [("IDEALIST", "idealist"), ("MIMIC-IV", "mimic"), ("eICU", "eicu")]:
        if not _have(key, "love_plot.csv"):
            continue
        rows = sorted(_csv(key, "love_plot.csv"), key=lambda r: -abs(float(r["smd_before"])))
        cats = [_feature_label(r["feature"]) for r in rows]
        spec = dict(cats=cats, title=cohort, val_title="|SMD|", val_min=0, val_fmt="0.00",
                    cat_rot=-2700000, groups=[("line", [
                        dict(name="Before IPW", values=[round(abs(float(r["smd_before"])), 4) for r in rows],
                             color=CRIMSON, marker=True),
                        dict(name="After IPW", values=[round(abs(float(r["smd_after"])), 4) for r in rows],
                             color=NAVY, marker=True),
                        dict(name="Threshold |SMD| = 0.10", values=[0.1] * len(rows), color="1F1F1F",
                             line=True, dash="dash")])])
        h = 3.0 if len(cats) < 10 else 3.5
        paras.append([_chart_run(part, spec, FULL_W, h, ids, f"Figure 5 {cohort}")])
    return paras


def fig6(part, ids):
    rows = {(r["cohort"], r["outcome"]): r for r in _csv("cross_registry_comparison.csv")}
    wanted = [("ANZICS APD (Plecko)", "mortality", "ANZICS APD (Plecko) mortality"),
              ("MIMIC-IV (Plecko)", "mortality", "MIMIC-IV (Plecko) mortality"),
              ("MIMIC-IV (this work)", "mortality", "MIMIC-IV (this work) mortality"),
              ("IDEALIST (this work)", "mortality", "IDEALIST mortality"),
              ("IDEALIST (this work)", "icu_postop", "IDEALIST ICU post-op"),
              ("IDEALIST (this work)", "icu_any_30d", "IDEALIST any ICU 30d"),
              ("eICU (this work)", "mortality", "eICU mortality"),
              ("eICU South (this work)", "mortality", "eICU South mortality")]
    wanted = [w for w in wanted if (w[0], w[1]) in rows]
    cats = [w[2] for w in wanted]
    series = [dict(name=COMP_NAMES[c], color=COMP_COLORS[c],
                   values=[round(float(rows[(w[0], w[1])][c]), 4) for w in wanted])
              for c in ["TV", "DE", "-IE", "-CE"]]
    spec = dict(cats=cats, val_title="Effect (pp)", val_fmt="0.0", gap=60, overlap=0,
                groups=[("bar", series)])
    return [[_chart_run(part, spec, FULL_W, 3.5, ids, "Figure 6 cross-registry comparison")]]


def fig7(part, ids):
    idj, mij = _json("idealist"), _json("mimic")
    items = [(f"IDEALIST {OUTCOME_LABELS[k]}", o) for k, o in idj["outcomes"].items()]
    items += [(f"MIMIC-IV {OUTCOME_LABELS[k]}", o) for k, o in mij["outcomes"].items()]
    if os.path.exists(os.path.join(OUT_BASE, "eicu", "results.json")):
        ej = _json("eicu")
        items += [(f"eICU {OUTCOME_LABELS[k]}", o) for k, o in ej["outcomes"].items()]
        items += [(f"eICU South {OUTCOME_LABELS[k]}", o) for k, o in ej["outcomes_south"].items()]
    cats = [c for c, _ in items]
    n = len(cats)
    spec = dict(cats=cats, val_title="−IE (pp), 95% bootstrap CI", val_min=-4.5, val_max=0.5,
                val_fmt="0.0", major_unit=0.5, cat_rot=-2700000, hide_legend=[0],
                groups=[
                    ("area", [dict(name="band offset", values=[-1.3] * n, color=None),
                              dict(name="Plecko ICU −IE range (−2.7 to −1.3 pp)",
                                   values=[-1.4] * n, color=CRIMSON, alpha=18000)]),
                    ("line", [dict(name="−IE (this work)", values=[round(o["-IE"], 4) for _, o in items],
                                   ci=[_ci(o, "-IE") for _, o in items],
                                   color=AMBER, marker=True, size=8)])])
    return [[_chart_run(part, spec, FULL_W, 4.4, ids, "Figure 7 indirect effect")]]


def _node(ids, x, y, w, h, lines, fill, border):
    """Rounded box: first line bold (the SFM role), the rest list the variables."""
    sid = ids.next()
    paras = ""
    for k, t in enumerate(lines):
        bold = "<w:b/>" if k == 0 else ""
        sz = 18 if k == 0 else 15
        paras += (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
                  f'<w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" '
                  f'w:cs="Calibri"/>{bold}<w:color w:val="1F1F1F"/><w:sz w:val="{sz}"/></w:rPr>'
                  f'<w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p>')
    return (f'<wps:wsp><wps:cNvPr id="{sid}" name="Node {sid}"/><wps:cNvSpPr/><wps:spPr>'
            f'<a:xfrm><a:off x="{int(x * EMU)}" y="{int(y * EMU)}"/><a:ext cx="{int(w * EMU)}" cy="{int(h * EMU)}"/>'
            f'</a:xfrm><a:prstGeom prst="roundRect"><a:avLst/></a:prstGeom>{_fill(fill)}'
            f'<a:ln w="22225">{_fill(border)}</a:ln></wps:spPr>'
            f'<wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx>'
            f'<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="45720" tIns="27432" rIns="45720" bIns="27432" '
            f'anchor="ctr" anchorCtr="0"><a:noAutofit/></wps:bodyPr></wps:wsp>')


def _arrow(ids, x1, y1, x2, y2, color="333F48", dash="solid", both=False, w=19050):
    """Straight arrow from (x1, y1) to (x2, y2), in inches; the arrowhead sits at (x2, y2)."""
    sid = ids.next()
    flip = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
    x, y = min(x1, x2), min(y1, y2)
    cx, cy = abs(x2 - x1), abs(y2 - y1)
    head = '<a:headEnd type="triangle" w="med" len="med"/>' if both else ""
    return (f'<wps:wsp><wps:cNvPr id="{sid}" name="Arrow {sid}"/><wps:cNvCnPr/><wps:spPr>'
            f'<a:xfrm{flip}><a:off x="{int(x * EMU)}" y="{int(y * EMU)}"/>'
            f'<a:ext cx="{int(cx * EMU)}" cy="{int(cy * EMU)}"/></a:xfrm>'
            f'<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom><a:noFill/>'
            f'<a:ln w="{w}">{_fill(color)}<a:prstDash val="{dash}"/>{head}'
            f'<a:tailEnd type="triangle" w="med" len="med"/></a:ln></wps:spPr><wps:bodyPr/></wps:wsp>')


def fig_dag(part, ids):
    """Standard Fairness Model causal diagram as an editable group of Word shapes.

    Layout follows Plecko & Bareinboim's SFM: X and Z joined by a dashed
    bidirected arc (possible shared unmeasured causes), Z -> W, Z -> Y,
    X -> W -> Y (indirect path) and X -> Y (direct path)."""
    W_IN, H_IN = 6.3, 3.75
    # node boxes (x, y, w, h) in inches
    X = (0.05, 1.45, 1.75, 0.8)
    Y = (4.5, 1.45, 1.75, 0.8)
    Z = (2.2, 0.05, 1.9, 0.85)
    Wb = (2.05, 2.75, 2.2, 0.85)
    sh = [
        _node(ids, *X, ["X: Race (exposure)", "White vs.", "African American/Black"], "FDF0DC", AMBER),
        _node(ids, *Z, ["Z: Confounders", "Age, sex", "SVI RPL Theme 1 (IDEALIST)"], "E3ECF7", NAVY),
        _node(ids, *Wb, ["W: Mediators", "Admission type, SOFA, CCI,", "DRG group (13 categories)"], "DDF1EE", TEAL),
        _node(ids, *Y, ["Y: Outcomes", "Mortality, ICU post-op admission,", "ICU stay or readmission, AKI"],
              "F6E0E4", CRIMSON),
    ]
    xr, xm = X[0] + X[2], X[1] + X[3] / 2
    yl, ym = Y[0], Y[1] + Y[3] / 2
    zc = Z[0] + Z[2] / 2
    wc = Wb[0] + Wb[2] / 2
    sh += [
        _arrow(ids, xr, xm, yl, ym, color=NAVY, w=25400),                         # X -> Y  (DE)
        _arrow(ids, X[0] + 1.3, X[1] + X[3], Wb[0], Wb[1] + 0.42, color=AMBER, w=25400),  # X -> W
        _arrow(ids, Wb[0] + Wb[2], Wb[1] + 0.42, Y[0] + 0.45, Y[1] + Y[3], color=AMBER, w=25400),  # W -> Y
        _arrow(ids, zc, Z[1] + Z[3], wc, Wb[1]),                                   # Z -> W
        _arrow(ids, Z[0] + Z[2], Z[1] + 0.6, Y[0] + 0.9, Y[1]),                    # Z -> Y
        _arrow(ids, X[0] + 0.9, X[1], Z[0], Z[1] + 0.6, color=TEAL, dash="dash", both=True),  # X <-> Z
    ]
    lab = lambda x, y, w, t, c: _shape(ids, x * EMU, y * EMU, w * EMU, 0.24 * EMU, t, sz=15, bold=True,
                                       color=c, align="center")
    sh += [
        lab(2.05, 1.5, 0.95, "DE", NAVY),
        lab(0.2, 2.95, 1.7, "IE: X → W → Y", AMBER),
        lab(0.05, 0.55, 1.75, "CE: X ↔ Z → Y", TEAL),
    ]
    Wd, Hd = int(W_IN * EMU), int(H_IN * EMU)
    did = ids.next()
    run = parse_xml(
        f'<w:r {NSDECL}><mc:AlternateContent><mc:Choice Requires="wpg"><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{Wd}" cy="{Hd}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{did}" name="SFM DAG {did}" descr="Standard Fairness Model causal diagram"/>'
        f'<wp:cNvGraphicFramePr/><a:graphic>'
        f'<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup">'
        f'<wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{Wd}" cy="{Hd}"/>'
        f'<a:chOff x="0" y="0"/><a:chExt cx="{Wd}" cy="{Hd}"/></a:xfrm></wpg:grpSpPr>{"".join(sh)}'
        f'</wpg:wgp></a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice></mc:AlternateContent></w:r>')
    return [[run]]


FIGURES = {
    "fig_dag_sfm.png": fig_dag,
    "fig1_cohort_characteristics.png": fig1,
    "fig2_decomposition_grid.png": fig2,
    "fig3_heterogeneous.png": fig3,
    "fig4_tipping_over.png": fig4,
    "fig5_love_plots.png": fig5,
    "fig6_cross_registry.png": fig6,
    "fig7_indirect_effect.png": fig7,
}


def _png_hashes():
    out = {}
    for fname, fn in FIGURES.items():
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            with open(path, "rb") as f:
                out[hashlib.sha1(f.read()).hexdigest()] = (fname, fn)
    return out


def nativize(path):
    doc = Document(path)
    part = doc.part
    hashes = _png_hashes()
    body = doc.element.body
    max_id = max([int(e.get("id")) for e in body.iter(qn("wp:docPr"))] or [0])
    ids = _Ids(max_id + 1000)
    replaced, dropped = [], set()

    for blip in list(body.iter(qn("a:blip"))):
        rid = blip.get(qn("r:embed"))
        if rid not in part.related_parts:
            continue
        h = hashlib.sha1(part.related_parts[rid].blob).hexdigest()
        if h not in hashes:
            continue
        fname, fn = hashes[h]
        p = blip
        while p is not None and p.tag != qn("w:p"):
            p = p.getparent()
        if p is None:
            continue
        ppr = p.find(qn("w:pPr"))
        anchor = p
        for runs in fn(part, ids):
            new_p = parse_xml(f'<w:p {NSDECL}><w:pPr><w:keepNext/><w:spacing w:before="60" w:after="60"/>'
                              f'<w:jc w:val="center"/></w:pPr></w:p>')
            if ppr is not None and ppr.find(qn("w:pStyle")) is not None:
                new_p.find(qn("w:pPr")).insert(0, parse_xml(
                    f'<w:pStyle {NSDECL} w:val="{ppr.find(qn("w:pStyle")).get(qn("w:val"))}"/>'))
            for k, r in enumerate(runs):
                if k:
                    new_p.append(parse_xml(f'<w:r {NSDECL}><w:t xml:space="preserve">  </w:t></w:r>'))
                new_p.append(r)
            anchor.addnext(new_p)
            anchor = new_p
        p.getparent().remove(p)
        dropped.add(rid)
        replaced.append(fname)

    for rid in dropped:
        part.drop_rel(rid)
    doc.save(path)
    return replaced


def main(paths):
    for p in paths:
        done = nativize(p)
        print(f"{os.path.basename(p)}: {len(done)} figure(s) converted to native Word objects"
              + (f" ({', '.join(f.split('_')[0] for f in done)})" if done else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
