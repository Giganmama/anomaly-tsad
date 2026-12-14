"""
build_report.py — сборка отчёта НИР: report/report.md -> Отчет_НИР.docx (+ PDF) по ГОСТ 7.32-2017.
Формулы вида $$...$$ автоматически нумеруются по разделам и верстаются по ГОСТ.
Шаги: подстановка таблиц/листинга -> pandoc (формулы в OMML) -> постобработка python-docx ->
обновление оглавления и экспорт в PDF через MS Word (COM).
"""
import os
import re
import subprocess
import sys

import pypandoc
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_MD = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "report/report.md")
OUT = os.path.join(ROOT, sys.argv[2] if len(sys.argv) > 2 else "Отчет_НИР.docx")
BUILD = os.path.join(ROOT, "build")
os.makedirs(BUILD, exist_ok=True)
REF = os.path.join(BUILD, "reference.docx")
PANDOC = pypandoc.get_pandoc_path()
FONT = "Times New Roman"


# ----------------------------------------------------------------------------
# 1. Подстановки
# ----------------------------------------------------------------------------
def ru_numbers(table: str) -> str:
    """Десятичная запятая и запись вида 1,2·10^k в таблицах."""
    def sci(m):
        mant, exp = m.group(1).replace(".", "{,}"), int(m.group(2))
        return "$" + mant + r"\cdot10^{" + str(exp) + "}$" if exp != 0 else "$" + mant + "$"
    table = re.sub(r"(?<![\w$])(\d+\.\d+)e([+-]\d+)", sci, table)
    table = re.sub(r"(?<=\d)\.(?=\d)", ",", table)
    table = table.replace(r"\|", r"\Vert{}").replace(" ± ", "±")
    # ширины столбцов pipe-таблицы задаются числом дефисов в строке-разделителе
    lines = table.splitlines()
    if len(lines) > 2 and set(lines[1].replace("|", "").strip()) <= set("-: "):
        cells = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if ln.strip()]
        rows = [r for i, r in enumerate(cells) if i != 1]
        ncol = len(cells[0])

        def vis(c):
            c = re.sub(r"\$[^$]*\$", "x" * 5, c)
            return len(c.replace("**", ""))

        def longest_word(c):
            c = re.sub(r"\$[^$]*\$", "x" * 5, c).replace("**", "")
            return max((len(t) for t in c.split()), default=1)

        # ширина столбца не меньше самого длинного неразрывного слова в нём,
        # иначе Word переносит заголовок по слогам («Сущнос|тей»)
        w = [max(min(16, max(vis(r[j]) for r in rows if j < len(r))),
                 max(longest_word(r[j]) for r in rows if j < len(r)) + 3)
             for j in range(ncol)]
        lines[1] = "|" + "|".join("-" * x for x in w) + "|"
        if len(lines[0]) < 80:
            lines[0] = lines[0] + " " * (80 - len(lines[0]))
    return "\n".join(lines)


def formula_tables(text: str) -> str:
    """Формула с номером -> таблица без рамок из трёх столбцов (номер справа)."""
    pat = re.compile(r'::: \{custom-style="Формула"\}\n⇥\$(.*?)\$⇥(\(\d+\))?\n:::', re.S)

    def rep(m):
        expr = m.group(1).strip().replace(r"\dfrac", r"\frac").replace(r"\displaystyle", "")
        num = m.group(2) or "⟦·⟧"
        return f"| ⟦F⟧ | $${expr}$$ | {num} |\n|---|{'-' * 60}|---|\n"

    return pat.sub(rep, text)



def number_formulas(text: str) -> str:
    """$$...$$ -> блок стиля «Формула» с номером вида (2.5).

    Номер складывается из номера раздела (последний встреченный заголовок
    верхнего уровня) и сквозного счётчика внутри него, как требует ГОСТ 7.32.
    """
    out, section, counter = [], 0, 0
    pos = 0
    pattern = re.compile(r"^# (\d+)\s|\$\$(.+?)\$\$", re.S | re.M)
    for m in pattern.finditer(text):
        out.append(text[pos:m.start()])
        pos = m.end()
        if m.group(1):
            section, counter = int(m.group(1)), 0
            out.append(m.group(0))
        else:
            counter += 1
            expr = " ".join(m.group(2).split())
            out.append('::: {custom-style="Формула"}\n⇥$' + expr
                       + f'$⇥({section}.{counter})\n:::')
    out.append(text[pos:])
    return "".join(out)


def preprocess(text: str) -> str:
    def inc(m):
        return open(os.path.join(ROOT, m.group(1)), encoding="utf-8").read()

    text = re.sub(r"\{\{include:([^}]+)\}\}", inc, text)

    def tab(m):
        p = os.path.join(ROOT, "results", m.group(1) + ".md")
        return ru_numbers(open(p, encoding="utf-8").read().strip())

    text = re.sub(r"\{\{(tab_[a-z0-9_]+)\}\}", tab, text)

    def code(m):
        p = os.path.join(ROOT, m.group(1))
        return "```\n" + open(p, encoding="utf-8").read().rstrip() + "\n```"

    text = re.sub(r"\{\{code:([^}]+)\}\}", code, text)
    return formula_tables(number_formulas(text))


# ----------------------------------------------------------------------------
# 2. Шаблон стилей
# ----------------------------------------------------------------------------
def set_font(style, size=14, bold=None, italic=None, name=FONT):
    f = style.font
    f.name = name
    f.size = Pt(size)
    f.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


def set_par(style, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=1.25, spacing=1.5, before=0, after=0,
            keep_next=None, page_break=None):
    pf = style.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Cm(indent)
    pf.left_indent = Cm(0)
    pf.right_indent = Cm(0)
    pf.line_spacing = spacing
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.widow_control = True
    if keep_next is not None:
        pf.keep_with_next = keep_next
    if page_break is not None:
        pf.page_break_before = page_break


def get_style(doc, name, base="Normal", kind=1):
    try:
        return doc.styles[name]
    except KeyError:
        st = doc.styles.add_style(name, kind)
        st.base_style = doc.styles[base]
        return st


def make_reference():
    with open(REF, "wb") as f:
        f.write(subprocess.run([PANDOC, "--print-default-data-file", "reference.docx"],
                               capture_output=True, check=True).stdout)
    doc = Document(REF)
    J, C, Lf = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT
    for name in ("Normal", "Body Text", "First Paragraph"):
        st = get_style(doc, name)
        set_font(st, 14)
        set_par(st)
    st = get_style(doc, "Compact")
    set_font(st, 11)
    set_par(st, align=C, indent=0, spacing=1.0)
    for lvl, (before, after, pb) in {1: (0, 18, True), 2: (18, 12, False), 3: (12, 6, False)}.items():
        st = get_style(doc, f"Heading {lvl}")
        set_font(st, 14, bold=True, italic=False)
        set_par(st, align=Lf, indent=1.25, before=before, after=after, keep_next=True, page_break=pb)
    custom = {
        "Формула": dict(align=Lf, indent=0, before=6, after=6),
        "Рисунок": dict(align=C, indent=0, spacing=1.0, before=6, after=0, keep_next=True),
        "ПодписьРисунка": dict(align=C, indent=0, before=6, after=6),
        "НазваниеТаблицы": dict(align=Lf, indent=0, before=6, after=0, keep_next=True),
        "Титул": dict(align=C, indent=0, spacing=1.15),
        "ТитулЛево": dict(align=Lf, indent=0, spacing=1.15),
        "СтруктЗаголовок": dict(align=C, indent=0, before=0, after=18, keep_next=True, page_break=True),
        "Без отступа": dict(align=J, indent=0),
        "Ключевые": dict(align=J, indent=1.25),
    }
    for name, kw in custom.items():
        st = get_style(doc, name)
        set_font(st, 14, bold=(name == "СтруктЗаголовок"))
        set_par(st, **kw)
    ts = get_style(doc, "Формула").paragraph_format.tab_stops
    ts.add_tab_stop(Cm(8.25), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Cm(16.5), WD_TAB_ALIGNMENT.RIGHT)
    st = get_style(doc, "Source Code")
    set_font(st, 9, name="Courier New")
    set_par(st, align=Lf, indent=0, spacing=1.0)
    try:
        set_font(doc.styles["Verbatim Char"], 9, name="Courier New")
    except KeyError:
        pass
    for name in ("Image Caption", "Table Caption", "Caption"):
        try:
            st = doc.styles[name]
            set_font(st, 14, italic=False)
            set_par(st, align=C, indent=0)
        except KeyError:
            pass
    for name in ("Hyperlink",):
        try:
            doc.styles[name].font.color.rgb = RGBColor(0, 0, 0)
        except KeyError:
            pass
    doc.save(REF)


# ----------------------------------------------------------------------------
# 3. Постобработка
# ----------------------------------------------------------------------------
def add_field(paragraph, instr):
    r = paragraph.add_run()
    for tag, extra in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = extra
            r._r.append(el)
        elif tag == "text":
            el = OxmlElement("w:t")
            el.text = extra
            r._r.append(el)
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            if tag == "begin":
                el.set(qn("w:dirty"), "true")
            r._r.append(el)
    return r


def set_table_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)
    # убрать условное форматирование стиля (полосы и т.п.)
    look = tblPr.find(qn("w:tblLook"))
    if look is not None:
        for a in list(look.attrib):
            look.attrib[a] = "0"


def format_formula_table(doc, tbl):
    # пустые строки (pandoc добавляет строку тела к строке-заголовку) не нужны
    for row in list(tbl.rows):
        if not row._tr.xpath(".//m:oMath") and all(not c.text.strip() for c in row.cells):
            tbl._tbl.remove(row._tr)
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    prev = tblPr.find(qn("w:tblBorders"))
    if prev is not None:
        tblPr.replace(prev, borders)
    else:
        tblPr.append(borders)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    look = tblPr.find(qn("w:tblLook"))
    if look is not None:
        for a in list(look.attrib):
            look.attrib[a] = "0"
    widths = [Cm(1.0), Cm(13.9), Cm(1.6)]
    for gc, w in zip(tbl._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w.twips)))
    tw = tblPr.find(qn("w:tblW"))
    if tw is not None:
        tw.set(qn("w:type"), "dxa")
        tw.set(qn("w:w"), str(int(sum(w.twips for w in widths))))
    for row in tbl.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, cell in enumerate(row.cells):
            cell.width = widths[j]
            cell.vertical_alignment = 1  # по центру
            tcPr = cell._tc.get_or_add_tcPr()
            tcb = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                el = OxmlElement(f"w:{edge}")
                el.set(qn("w:val"), "nil")
                tcb.append(el)
            tcPr.append(tcb)
            for cp in cell.paragraphs:
                cp.style = doc.styles["Формула"]
                cp.paragraph_format.space_before = Pt(3)
                cp.paragraph_format.space_after = Pt(3)
                cp.alignment = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT][j]
                for r in cp.runs:
                    if r.text.strip() in ("⟦F⟧", "⟦·⟧"):
                        r.text = ""


def postprocess(path):
    doc = Document(path)
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    sec.footer_distance = Cm(1.0)
    sec.different_first_page_header_footer = True
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Cm(0)
    add_field(fp, "PAGE")

    for p in doc.paragraphs:
        # табуляции в формулах
        for r in p.runs:
            if "⇥" in r.text:
                r.text = r.text.replace("⇥", "\t")
        if p.style.name == "Heading 1":
            t = p.text.strip()
            if t and t == t.upper():
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Cm(0)
        if p.text.strip() == "[[TOC]]":
            for r in p.runs:
                r.text = ""
            p.style = doc.styles["Без отступа"]
            add_field(p, 'TOC \\o "1-2" \\h \\z \\u')
        if p.text.strip() == "[[PAGEBREAK]]":
            for r in p.runs:
                r.text = ""
            br = OxmlElement("w:br")
            br.set(qn("w:type"), "page")
            p.runs[0]._r.append(br) if p.runs else p.add_run()._r.append(br)

    title_space = {"ОТЧЁТ": 96, "Выполнил": 84, "Москва 2026": 150, "Институт": 18}
    for p in doc.paragraphs[:40]:
        for key, pt in title_space.items():
            if p.text.strip().startswith(key):
                p.paragraph_format.space_before = Pt(pt)

    for tbl in list(doc.tables):
        if tbl.rows[0].cells[0].text.strip() == "⟦F⟧":
            format_formula_table(doc, tbl)
            continue
        set_table_borders(tbl)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for row in tbl.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.style = doc.styles["Compact"]
        # шапка таблицы — повторять на каждой странице, не жирная
        trPr = tbl.rows[0]._tr.get_or_add_trPr()
        h = OxmlElement("w:tblHeader")
        trPr.append(h)

    # обновить поля при открытии
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    settings.append(uf)
    doc.save(path)


def word_finalize(path):
    """Обновить оглавление/поля и экспортировать PDF средствами MS Word."""
    try:
        import win32com.client
    except ImportError:
        print("pywin32 не установлен — оглавление обновится при открытии в Word")
        return None
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(os.path.abspath(path))
        for toc in d.TablesOfContents:
            toc.Update()
        d.Fields.Update()
        for toc in d.TablesOfContents:
            toc.Update()
        # Word пересобирает оглавление своими встроенными стилями, поэтому
        # выравнивание правим после обновления, а не в шаблоне: иначе длинный
        # заголовок растягивается по ширине и выходит за левое поле
        for toc in d.TablesOfContents:
            for par in toc.Range.Paragraphs:
                par.Alignment = 0            # по левому краю
                par.FirstLineIndent = 0
        pages = d.ComputeStatistics(2)
        # убрать флаг обновления полей, чтобы Word не спрашивал при открытии
        d.Save()
        pdf = os.path.splitext(path)[0] + ".pdf"
        d.ExportAsFixedFormat(os.path.abspath(pdf), 17)
        d.Close(False)
        return pages
    finally:
        word.Quit()


def strip_update_fields(path):
    doc = Document(path)
    for el in doc.settings.element.findall(qn("w:updateFields")):
        doc.settings.element.remove(el)
    doc.save(path)


def build(pages_hint="XX"):
    make_reference()
    md = preprocess(open(SRC_MD, encoding="utf-8").read()).replace("{{PAGES}}", str(pages_hint))
    tmp_md = os.path.join(BUILD, "report_full.md")
    open(tmp_md, "w", encoding="utf-8").write(md)
    args = [PANDOC, tmp_md, "-f", "markdown+tex_math_dollars-implicit_figures-auto_identifiers", "-t", "docx",
            "--reference-doc", REF, "--resource-path", ROOT + os.pathsep + os.path.dirname(SRC_MD),
            "--syntax-highlighting=none", "-o", OUT]
    subprocess.run(args, check=True)
    postprocess(OUT)
    pages = word_finalize(OUT)
    strip_update_fields(OUT)
    print("Страниц:", pages)
    return pages


if __name__ == "__main__":
    n1 = build()
    if n1:
        n2 = build(n1)   # второй проход: число страниц в реферате
        if n2 != n1:
            build(n2)
