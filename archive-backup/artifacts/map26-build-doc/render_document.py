from pathlib import Path
from html import escape
from urllib.parse import quote
import math
import re
import xml.etree.ElementTree as ET
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Flowable, KeepTogether

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
ARTIFACTS = ROOT / 'artifacts/map26-build-doc'
SVG = ET.parse(DOCS / 'MAP26_BUILD.svg').getroot()
SVG_WIDTH, SVG_HEIGHT = float(SVG.attrib['width']), float(SVG.attrib['height'])
pdfmetrics.registerFont(TTFont('DocChinese', '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'))
pdfmetrics.registerFontFamily('DocChinese', normal='DocChinese', bold='DocChinese', italic='DocChinese', boldItalic='DocChinese')
pdfmetrics.registerFont(TTFont('DocLatin', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DocLatinBold', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
pdfmetrics.registerFontFamily('DocLatin', normal='DocLatin', bold='DocLatinBold', italic='DocLatin', boldItalic='DocLatinBold')
STYLES = {
    'title': (36, True, '#172c3c'), 'subtitle': (23, False, '#526574'),
    'label': (22, True, '#172c3c'), 'node-title': (27, True, '#172c3c'),
    'body': (20, False, '#435a69'), 'number': (23, True, '#ffffff'),
}

def color(value):
    if len(value)==4 and value.startswith('#'):
        value='#'+''.join(ch*2 for ch in value[1:])
    return colors.HexColor(value)

def runs(value, bold=False):
    return [('DocLatinBold' if bold else 'DocLatin', part) if ord(part[0])<0x3000 else ('DocChinese',part)
            for part in re.findall(r'[\u0000-\u2fff]+|[^\u0000-\u2fff]+',value)]

def text_width(value,size,bold=False):
    return sum(pdfmetrics.stringWidth(part,font,size) for font,part in runs(value,bold))

def draw_text(c,value,x,y,size,fill,bold=False):
    c.setFillColor(color(fill)); c.setStrokeColor(color(fill))
    text=c.beginText(x,y)
    for font,part in runs(value,bold):
        text.setFont(font,size)
        text.setTextRenderMode(2 if bold and font=='DocChinese' else 0)
        c.setLineWidth(.3)
        text.textOut(part)
    c.drawText(text)

def draw_diagram(c, width):
    c.saveState()
    c.scale(width / SVG_WIDTH, width / SVG_WIDTH)
    for element in SVG.iter():
        tag = element.tag.rsplit('}', 1)[-1]
        a = element.attrib
        if tag == 'rect':
            x,y,w,h = [float(a.get(k, 0)) for k in ('x','y','width','height')]
            c.setFillColor(color(a.get('fill', '#fff')))
            c.setStrokeColor(color(a.get('stroke', '#fff')))
            c.setLineWidth(float(a.get('stroke-width', 1)))
            c.roundRect(x, SVG_HEIGHT-y-h, w, h, float(a.get('rx', 0)), stroke=int('stroke' in a), fill=1)
        elif tag == 'circle':
            c.setFillColor(color(a['fill']))
            c.circle(float(a['cx']), SVG_HEIGHT-float(a['cy']), float(a['r']), stroke=0, fill=1)
        elif tag == 'path' and a.get('class') == 'edge':
            points=[]
            tokens=re.findall(r'[MVH]|-?\d+(?:\.\d+)?', a['d'])
            i=0
            x=y=0
            while i < len(tokens):
                cmd=tokens[i]; i+=1
                if cmd=='M': x=float(tokens[i]); y=float(tokens[i+1]); i+=2
                elif cmd=='V': y=float(tokens[i]); i+=1
                elif cmd=='H': x=float(tokens[i]); i+=1
                points.append((x, SVG_HEIGHT-y))
            path=c.beginPath(); path.moveTo(*points[0])
            for point in points[1:]: path.lineTo(*point)
            c.setStrokeColor(colors.HexColor('#64748b')); c.setLineWidth(3)
            c.drawPath(path, stroke=1, fill=0)
            start,end=points[-2:]
            angle=math.atan2(end[1]-start[1], end[0]-start[0])
            bx=end[0]-18*math.cos(angle); by=end[1]-18*math.sin(angle)
            arrow=c.beginPath(); arrow.moveTo(*end)
            arrow.lineTo(bx+8*math.sin(angle), by-8*math.cos(angle))
            arrow.lineTo(bx-8*math.sin(angle), by+8*math.cos(angle)); arrow.close()
            c.setFillColor(colors.HexColor('#64748b')); c.drawPath(arrow, stroke=0, fill=1)
        elif tag == 'text':
            value=''.join(element.itertext())
            size,bold,fill=STYLES[a['class']]
            size=float(a.get('font-size',size))
            custom=re.search(r'fill:([^;]+)',a.get('style',''))
            if custom: fill=custom.group(1)
            x=float(a['x']); y=SVG_HEIGHT-float(a['y'])
            if a.get('text-anchor')=='middle' or a['class']=='number':
                x-=text_width(value,size,bold)/2
            if a['class']=='node-title' and x+text_width(value,size,bold) > (1050 if x>580 else 895)-16:
                raise ValueError('Diagram label overflows: '+value)
            draw_text(c,value,x,y,size,fill,bold)
    c.restoreState()

class Diagram(Flowable):
    def __init__(self,width):
        Flowable.__init__(self)
        self.width=width; self.height=width*SVG_HEIGHT/SVG_WIDTH
    def draw(self): draw_diagram(self.canv,self.width)

figure=canvas.Canvas(str(ARTIFACTS/'diagram.pdf'),pagesize=(SVG_WIDTH,SVG_HEIGHT))
figure.setTitle('26期总地图构建流程')
draw_diagram(figure,SVG_WIDTH); figure.save()

body=ParagraphStyle('Body',fontName='DocChinese',fontSize=10.5,leading=17,spaceAfter=9,wordWrap='CJK',textColor=colors.HexColor('#243b4a'),alignment=TA_LEFT)
title=ParagraphStyle('Title',parent=body,fontSize=21,leading=29,spaceAfter=15,keepWithNext=True)
heading=ParagraphStyle('Heading',parent=body,fontSize=14,leading=21,spaceBefore=12,spaceAfter=8,keepWithNext=True)
subheading=ParagraphStyle('Subheading',parent=body,fontSize=11.5,leading=18,spaceBefore=9,spaceAfter=6,keepWithNext=True)
cell=ParagraphStyle('Cell',parent=body,fontSize=9,leading=14,spaceAfter=0)


def plain(value):
    return ''.join('<font name="DocLatin">'+escape(part)+'</font>' if font=='DocLatin' else escape(part)
                   for font,part in runs(value))

def inline(value):
    result=[]; start=0
    for match in re.finditer(r'\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`|\*\*([^*]+)\*\*',value):
        result.append(plain(value[start:match.start()]))
        if match.group(1):
            result.append('<link href="'+quote((DOCS/match.group(2)).resolve().as_uri(),safe=':/%')+'" color="#226491">'+plain(match.group(1))+'</link>')
        elif match.group(3): result.append('<font name="Courier" size="9">'+escape(match.group(3))+'</font>')
        else: result.append('<b>'+plain(match.group(4))+'</b>')
        start=match.end()
    result.append(plain(value[start:]))
    return ''.join(result)

lines=(DOCS/'MAP26_BUILD.md').read_text().splitlines()
story=[]
i=0
while i<len(lines):
    line=lines[i].strip()
    if not line:
        i+=1;continue
    if line.startswith('# '): story.append(Paragraph(inline(line[2:]),title))
    elif line.startswith('## '): story.append(Paragraph(inline(line[3:]),heading))
    elif line.startswith('### '): story.append(Paragraph(inline(line[4:]),subheading))
    elif line.startswith('!['): story.extend([Diagram(A4[0]-96),Spacer(1,8)])
    elif line.startswith('|'):
        rows=[]
        header=None
        while i<len(lines) and lines[i].strip().startswith('|'):
            values=[v.strip() for v in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',v) for v in values):
                if header is None: header=values
                rows.append([Paragraph(inline(v),cell) for v in values])
            i+=1
        n=len(rows[0]); width=A4[0]-96
        widths=[width*.22,width*.36,width*.42] if n==3 else [width*.30,width*.70]
        if n==4:
            widths=[width*.13,width*.30,width*.27,width*.30]
        if header and header[0]=='产物':
            widths=[width*.40,width*.36,width*.24]
        table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eef3f7')),
            ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#b7c7d3')),
            ('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#dbe3e9')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
        ]))
        group=[]
        if story and isinstance(story[-1],Paragraph):
            group.insert(0,story.pop())
        while story and isinstance(story[-1],Paragraph) and story[-1].style.name in ('Heading','Subheading'):
            group.insert(0,story.pop())
        story.append(KeepTogether(group+[table,Spacer(1,9)]))
        continue
    else:
        paragraph=[line]
        while i+1<len(lines) and lines[i+1].strip() and not lines[i+1].startswith(('#','|','![')):
            i+=1;paragraph.append(lines[i].strip())
        story.append(Paragraph(inline(' '.join(paragraph)),body))
    i+=1


def footer(c,doc):
    c.saveState()
    draw_text(c,'26期总地图构建说明',48,25,8,'#607582')
    draw_text(c,str(doc.page),A4[0]-48-text_width(str(doc.page),8),25,8,'#607582')
    c.restoreState()

class Document(SimpleDocTemplate):
    def afterFlowable(self,flowable):
        if isinstance(flowable,Paragraph) and flowable.style.name in ('Heading','Subheading'):
            key='section-'+str(getattr(self,'section_count',0))
            self.section_count=getattr(self,'section_count',0)+1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.getPlainText(),key,0 if flowable.style.name=='Heading' else 1,closed=False)

pdf=Document(str(DOCS/'MAP26_BUILD.pdf'),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=40,bottomMargin=43,title='26期总地图构建说明',author='园区记忆项目')
pdf.build(story,onFirstPage=footer,onLaterPages=footer)
print('Generated figure PDF and document PDF')
