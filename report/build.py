"""依官方規定產生報告 Word 檔：A4 直式；上下 2.54cm、左 3.17cm、右 3.0cm；
中文標楷體（DFKai-SB）、英數 Times New Roman；題目 20pt 粗體、內文 12pt、單行間距。
    python report/build.py report/content.json 輸出.docx（需要 python-docx）
"""
import json
import os
import sys

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(sys.argv[1], encoding="utf8"))
OUT = sys.argv[2]
BODY, TITLE, INFO = 12, 20, 14
CONTENT_CM = 21.0 - 3.17 - 3.0

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.PORTRAIT
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = sec.bottom_margin = Cm(2.54)
sec.left_margin, sec.right_margin = Cm(3.17), Cm(3.0)


def set_font(run, size=BODY, bold=False, highlight=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    if italic:
        run.font.italic = True
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for k in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(k), "Times New Roman")
    fonts.set(qn("w:eastAsia"), "DFKai-SB")
    if highlight:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


# 預設樣式也設成同樣字型，避免空段落或頁碼用到其他字型
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(BODY)
rpr = normal.element.get_or_add_rPr()
f = rpr.find(qn("w:rFonts"))
if f is None:
    f = OxmlElement("w:rFonts")
    rpr.insert(0, f)
f.set(qn("w:eastAsia"), "DFKai-SB")
normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=4, first=None, left=None, hanging=None, keep=False, container=None):
    p = (container or doc).add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if first:
        pf.first_line_indent = Pt(first)
    if left is not None:
        pf.left_indent = Pt(left)
    if hanging:
        pf.first_line_indent = Pt(-hanging)
    pf.keep_with_next = keep
    return p


def add(p, text, size=BODY, bold=False, highlight=False):
    set_font(p.add_run(text), size, bold, highlight)


def cell_shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    nxt = next((tcpr.find(qn(t)) for t in ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark")
                if tcpr.find(qn(t)) is not None), None)
    if nxt is not None:
        nxt.addprevious(shd)
    else:
        tcpr.append(shd)


def make_table(rows, widths_cm, head_rows=(0,), size=11, align=WD_ALIGN_PARAGRAPH.LEFT, heights=None, head_cells=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, r in enumerate(rows):
        if heights:
            t.rows[i].height = Cm(heights[i])
        for j, txt in enumerate(r):
            c = t.cell(i, j)
            c.width = Cm(widths_cm[j])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            head = (head_cells(i, j) if head_cells else i in head_rows)
            if head:
                cell_shade(c, "E8E8E8")
            c.paragraphs[0]._element.getparent().remove(c.paragraphs[0]._element)
            for line in str(txt).split("\n"):
                p = para(align=align, after=0, container=c)
                add(p, line, size, bold=head)
    return t


def figure(item):
    p = para(WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, keep=True)
    p.add_run().add_picture(os.path.join(HERE, item["fig"]), width=Cm(min(item.get("width", 14), CONTENT_CM)))
    cap = para(WD_ALIGN_PARAGRAPH.CENTER, after=8)
    add(cap, item["caption"])


def body(item):
    if isinstance(item, str):
        add(para(first=24), item)
    elif "fig" in item:
        figure(item)
    elif "table" in item:
        cap = para(WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, keep=True)
        add(cap, item["caption"])
        make_table(item["table"], [w / 567 for w in item["widths"]], size=12)
        para(after=6)
    elif "refs" in item:
        for r in item["refs"]:
            rp = para(WD_ALIGN_PARAGRAPH.LEFT, left=24, hanging=24, after=3)
            for i, seg in enumerate(r.split("*")):  # APA：*...* 內為斜體（書名、會議論文集名、軟體名）
                if seg:
                    set_font(rp.add_run(seg), BODY, italic=(i % 2 == 1))
    else:
        p = para(first=24)
        add(p, item["lead"], bold=True)
        add(p, item["text"], highlight=item.get("placeholder", False))


for (t,) in C["header"]["lines"]:
    add(para(WD_ALIGN_PARAGRAPH.CENTER, after=6), t, TITLE, bold=True)
para(after=6)
for k, v, ph in C["header"]["info"]:
    p = para(WD_ALIGN_PARAGRAPH.LEFT, after=3)
    add(p, k, INFO)
    add(p, v, INFO, highlight=ph)
for s in C["sections"]:
    add(para(WD_ALIGN_PARAGRAPH.LEFT, before=18, after=8, keep=True), s["title"], TITLE, bold=True)
    for item in s["body"]:
        body(item)

# 作者聯絡資料表（依官方範本欄位；個資由隊員自行填寫）
p = para(after=0)
p.add_run().add_break(WD_BREAK.PAGE)
add(para(WD_ALIGN_PARAGRAPH.CENTER, after=10), "作者聯絡資料表", 20, bold=True)
rows = [
    ["隊伍名稱", "", "Private Leaderboard成績", "", "Private Leaderboard名次", ""],
    ["身分\n（隊長/隊員）",
     "姓名\n（中英皆需填寫）\n（英文寫法為名, 姓，例：Xiao-Ming, Wu，名須加連字號，姓前須加逗號）",
     "學校＋系所中文全稱\n（請填寫完整全名，勿縮寫）\n（社會人士請寫公司＋職稱）",
     "學校＋系所英文全稱\n（請填寫完整全名，勿縮寫）\n（社會人士請寫公司＋職稱）", "電話", "E-mail"],
    ["隊長", "", "", "", "", ""], ["隊員1", "", "", "", "", ""], ["隊員2", "", "", "", "", ""],
    ["隊員3", "", "", "", "", ""], ["隊員4", "", "", "", "", ""],
]
make_table(rows, [2.0, 3.0, 2.6, 3.0, 1.8, 2.43], size=10, align=WD_ALIGN_PARAGRAPH.CENTER,
           heights=[1.0, 3.6] + [1.3] * 5, head_cells=lambda i, j: i == 1 or (i == 0 and j % 2 == 0))
add(para(WD_ALIGN_PARAGRAPH.JUSTIFY, before=8),
    "★註1：請確認上述資料與AI CUP報名系統中填寫之內容相同。自2023年起，獎狀製作將依據報名系統中填寫內容為準，"
    "有特殊狀況需修正者，請主動於報告繳交期限內來信moe.ai.ncu@gmail.com。報告繳交截止時間後將不予修改。")
add(para(WD_ALIGN_PARAGRAPH.JUSTIFY, before=4),
    "★註2：報告word檔名請統一格式為：「TEAM_？？？？_圍棋棋力與風格預測競賽—競賽一：從圍棋棋譜集辨識玩家」")

# 頁碼
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run()
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
    r._element.append(el)
set_font(r, 10)

zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None and zoom.get(qn("w:percent")) is None:
    zoom.set(qn("w:percent"), "100")
doc.save(OUT)
print("寫入", OUT)
