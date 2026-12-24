"""Map pandoc's paragraph and table styles onto Manuscript_Template_v2.docx styles.

Run after pandoc (--reference-doc=Manuscript_Template_v2.docx) and before
word_native_figures.py:  python causal_sfm/apply_template_styles.py file.docx
"""
import re
import sys

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

PANDOC_STYLES = {"BodyText", "FirstParagraph", "Compact", "BlockText"}


def main(path):
    d = Document(path)
    for ps in list(d.element.body.iter(qn("w:pStyle"))):
        if ps.get(qn("w:val")) in PANDOC_STYLES:  # undefined in the template -> Normal
            ps.getparent().remove(ps)
    for t in d.tables:
        t.style = d.styles["Table Grid"]
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    pf = p.paragraph_format
                    pf.line_spacing, pf.space_before, pf.space_after = 1.0, Pt(0), Pt(0)
                    for r in p.runs:
                        r.font.size = Pt(10)
    # Keep headings and figure/table titles on the same page as what follows them,
    # and leave a gap after each table.
    for p in d.paragraphs:
        if p.style.name.startswith("Heading") or re.match(r"(e?(Figure|Table) \d+\.|[AB]\. )", p.text):
            p.paragraph_format.keep_with_next = True
        prev = p._p.getprevious()
        if prev is not None and prev.tag == qn("w:tbl"):
            p.paragraph_format.space_before = Pt(10)
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
