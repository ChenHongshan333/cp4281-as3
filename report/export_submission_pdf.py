"""Offline export of the reviewed Markdown report; uses existing runtime packages."""
from pathlib import Path
import sys, re, json, hashlib, shutil, html

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(r'C:\Users\pc\AppData\Local\Programs\Python\Python313\Lib\site-packages')
from markdown_it import MarkdownIt
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

OUT = ROOT / 'as3_submission'
QA = ROOT / 'tmp' / 'pdfs'
OUT.mkdir(exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)
for name, file in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Arial-Italic','ariali.ttf'),('Arial-BoldItalic','arialbi.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(Path('C:/Windows/Fonts') / file)))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-BoldItalic')
pdfmetrics.registerFont(TTFont('MathSymbols', r'C:\Users\pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\share\fonts\DejaVuSans.ttf'))

BLUE=colors.HexColor('#17324d')
styles={
 'body':ParagraphStyle('body',fontName='Arial',fontSize=10.2,leading=14.3,spaceAfter=7,splitLongWords=True,alignment=TA_JUSTIFY),
 'title':ParagraphStyle('title',fontName='Arial-Bold',fontSize=23,leading=28,textColor=BLUE,spaceAfter=15),
 'h2':ParagraphStyle('h2',fontName='Arial-Bold',fontSize=16,leading=20,textColor=BLUE,spaceBefore=15,spaceAfter=10,keepWithNext=True),
 'h3':ParagraphStyle('h3',fontName='Arial-Bold',fontSize=12.8,leading=17,textColor=BLUE,spaceBefore=13,spaceAfter=7,keepWithNext=True),
 'h4':ParagraphStyle('h4',fontName='Arial-Bold',fontSize=11,leading=15,spaceBefore=10,spaceAfter=6,keepWithNext=True),
 'cell':ParagraphStyle('cell',fontName='Arial',fontSize=8.4,leading=11.3,spaceAfter=0,splitLongWords=True),
 'caption':ParagraphStyle('caption',fontName='Arial-Italic',fontSize=9,leading=12,spaceBefore=7,spaceAfter=12,alignment=TA_JUSTIFY),
 'equation':ParagraphStyle('equation',fontName='Arial',fontSize=11,leading=18,spaceBefore=5,spaceAfter=10,leftIndent=12),
}
WIDTH=A4[0]-88

blocks=[
 "PSNR(I, I') = -10 log<sub>10</sub>(mean((I - I')<super>2</super>)).",
 's(x; a, b) = (x - a) / (b - a).',
 'q = floor((2S + 257n) / (2 × 257n)),',
 'h<sub>L</sub> = Σ<sub>i=1..4</sub> a<sub>i</sub> φ(l<sub>i</sub>).',
 'FiLM(F, c) = GN(F) ⊙ (1 + γ(c)) + β(c).',
 'E<sub>temp</sub> = (1/95) Σ<sub>t=0..94</sub> mean<sub>RGB,pixels</sub> |(ŷ<sub>t+1</sub> - ŷ<sub>t</sub>) - (y<sub>t+1</sub> - y<sub>t</sub>)|.',
 'p̃ = clip(p + g<sub>φ</sub>([p, c]), 0, 1),',
 'L = L<sub>1</sub> + 0.15L<sub>LPIPS</sub> + 0.1L<sub>grad</sub>,<br/>L<sub>grad</sub> = ½(mean|Δ<sub>x</sub>r| + mean|Δ<sub>y</sub>r|), &nbsp; r = p̃ - y.',
]
inline={
 '[-1,1]^3':'[-1,1]<super>3</super>',r'U(45,180)/\sqrt{n}':'U(45,180)/√n',r'\sqrt{n}':'√n',r'1/\sqrt{n}':'1/√n',
 r'65535=255\cdot257':'65535 = 255 × 257',r'N\times62':'N × 62',r'3\times128\times128':'3 × 128 × 128',
 'a_i':'a<sub>i</sub>','h_L':'h<sub>L</sub>',r'\sqrt{2}':'√2',
 r'L_1+0.15\,\operatorname{LPIPS}_{\mathrm{VGG}}':'L<sub>1</sub> + 0.15 LPIPS<sub>VGG</sub>',
 r'2\times10^{-4}':'2 × 10<super>-4</super>','10^{-5}':'10<super>-5</super>','10^{-12}':'10<super>-12</super>',
 r'\operatorname{clip}(4|\hat y-y|,0,1)':'clip(4|ŷ - y|, 0, 1)',
 r'0°,3.75°,\ldots,356.25°':'0°, 3.75°, …, 356.25°',r'E_{\mathrm{temp}}':'E<sub>temp</sub>',
 '10^{-6}':'10<super>-6</super>',r'2.83\times10^{-8}':'2.83 × 10<super>-8</super>',
 r'\sin(\pi x/2)':'sin(πx/2)',r'\cos(\pi x/2)':'cos(πx/2)',r'\sin(\pi y/2)':'sin(πy/2)',r'\cos(\pi y/2)':'cos(πy/2)',
 r'|\Delta_x r|':'|Δ<sub>x</sub>r|',r'|\Delta_y r|':'|Δ<sub>y</sub>r|',
}
source=(ROOT/'REPORT.md').read_text(encoding='utf-8')
found_blocks=re.findall(r'\$\$[\s\S]*?\$\$',source)
assert len(found_blocks)==len(blocks),(len(found_blocks),len(blocks))
for i, original in enumerate(found_blocks): source=source.replace(original,f'\n\nEQUATIONBLOCK{i}\n\n',1)
def math_inline(m):
    tex=m.group(1)
    if tex in inline: return inline[tex]
    if '\\' in tex or '^' in tex or '_' in tex: raise ValueError('Unmapped math: '+tex)
    return html.escape(tex)
source=re.sub(r'\$([^$\n]+)\$',math_inline,source)
source=source.translate(str.maketrans({'\u2011':'-','\u2013':'-','\u2014':'-','\u2212':'-'}))
tokens=MarkdownIt('commonmark',{'html':True}).enable('table').parse(source)

def symbols(s):
    # Embed a symbol-complete font for mathematical operators and the combining tilde.
    return re.sub('p̃|[Σ⊙√φγβπΔŷ]+',lambda m:'<font name="MathSymbols">'+m.group()+'</font>',s)

evidence_mode=False
def rich(toks):
    parts=[]
    targets=[]
    for t in toks or []:
        if t.type=='text': parts.append(html.escape(t.content))
        elif t.type=='code_inline': parts.append('<font size="8.5">'+html.escape(t.content)+'</font>')
        elif t.type in ('strong_open','strong_close'): parts.append('<b>' if t.type.endswith('open') else '</b>')
        elif t.type in ('em_open','em_close'): parts.append('<i>' if t.type.endswith('open') else '</i>')
        elif t.type in ('softbreak','hardbreak'): parts.append(' ' if t.type=='softbreak' else '<br/>')
        elif t.type=='html_inline': parts.append(t.content)
        elif t.type=='link_open':
            target=t.attrGet('href');targets.append(target)
        elif t.type=='link_close':
            target=targets.pop()
            if evidence_mode: parts.append(' <font size="7.3">('+html.escape(target)+')</font>')
            elif target.endswith('.mp4'): parts.append(' ('+html.escape(Path(target).name)+')')
        elif t.type=='image': pass
        else: raise ValueError('Unsupported inline '+t.type)
    return symbols(''.join(parts))

story=[]; image_records=[]; table_count=0
i=0
while i<len(tokens):
    t=tokens[i]
    if t.type=='heading_open':
        level=int(t.tag[1:]); content=rich(tokens[i+1].children)
        if level==2 and content=='Contents':
            story.append(PageBreak())
            story.append(Paragraph('Contents',styles['h2']))
            toc=TableOfContents()
            toc.levelStyles=[
                ParagraphStyle('toc0',fontName='Arial-Bold',fontSize=9.5,leading=12,spaceBefore=2,textColor=BLUE),
                ParagraphStyle('toc1',fontName='Arial',fontSize=9,leading=11.5,leftIndent=12,spaceBefore=0),
                ParagraphStyle('toc2',fontName='Arial',fontSize=8.6,leading=11,leftIndent=25,spaceBefore=0),
            ]
            toc.dotsMinLevel=0
            story.append(toc)
            # Replace the Markdown navigation with a generated, paginated PDF TOC.
            i+=3
            while i<len(tokens) and tokens[i].type!='heading_open': i+=1
            continue
        if level==2 and content.startswith(('Part 1:', 'Part 2:', 'Evidence and')) and story: story.append(PageBreak())
        if level==2 and content.startswith('Evidence and'): evidence_mode=True
        heading=Paragraph(content,styles['title' if level==1 else 'h'+str(level)])
        if level in (2,3) or (level==4 and (re.match(r'E[1-7]:',content) or content.startswith('Model '))):
            heading._toc_level=level-2
            heading._toc_key='section_'+str(i)
            heading._toc_text=content
        story.append(heading); i+=3;continue
    if t.type=='paragraph_open':
        child=tokens[i+1]
        if child.content.startswith('EQUATIONBLOCK'):
            idx=int(child.content[len('EQUATIONBLOCK'):]);story.append(Paragraph(symbols(blocks[idx]),styles['equation'])); i+=3;continue
        images=[x for x in child.children if x.type=='image']
        if images:
            assert len(images)==1
            path=ROOT/images[0].attrGet('src'); PILImage.open(path).verify()
            with PILImage.open(path) as im: w,h=im.size
            # Six E3 plates receive nearly full A4 pages, preserving embedded labels.
            maxh=625 if '/e3_v1/' in path.as_posix() else 540
            scale=min(WIDTH/w,maxh/h)
            img=Image(str(path),width=w*scale,height=h*scale)
            caption=[]
            if i+5<len(tokens) and tokens[i+3].type=='paragraph_open' and tokens[i+4].content.startswith('*Figure '):
                caption=[Paragraph(rich(tokens[i+4].children),styles['caption'])]; i+=3
            story.append(KeepTogether([Spacer(1,7),img]+caption))
            image_records.append({'path':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'drawn_width_points':w*scale,'drawn_height_points':h*scale})
        else:
            story.append(Paragraph(rich(child.children),styles['body']))
        i+=3;continue
    if t.type=='table_open':
        rows=[];row=[];headers=0;j=i+1
        while tokens[j].type!='table_close':
            u=tokens[j]
            if u.type=='tr_open': row=[]
            elif u.type=='inline':row.append(Paragraph(rich(u.children),styles['cell']))
            elif u.type=='tr_close':rows.append(row)
            j+=1
        n=len(rows[0]);
        # Wide prose tables benefit from a narrow setting/parameter column.
        if n==2: widths=[WIDTH*.32,WIDTH*.68]
        elif n==3: widths=[WIDTH*.27,WIDTH*.365,WIDTH*.365]
        elif n==6: widths=[WIDTH*.26]+[WIDTH*.148]*5 if len(rows)>9 else [WIDTH/n]*n
        else: widths=[WIDTH/n]*n
        tab=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT',rowSplitRange=(2,-2) if len(rows)>4 else None)
        tab.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf3')),('LINEBELOW',(0,0),(-1,0),.7,BLUE),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#d5dce3')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f8fafc')])]))
        story.extend([tab,Spacer(1,10)]);table_count+=1;i=j+1;continue
    if t.type=='bullet_list_open':
        i+=1;continue
    if t.type=='list_item_open':
        # All report lists contain one paragraph each.
        assert tokens[i+1].type=='paragraph_open'
        story.append(Paragraph('• '+rich(tokens[i+2].children),styles['body']));i+=5;continue
    if t.type in ('bullet_list_close','hr'):i+=1;continue
    raise ValueError('Unsupported block '+t.type+' at '+str(i))

def footer(c,doc):
    c.saveState();c.setStrokeColor(colors.HexColor('#c9d3dd'));c.setLineWidth(.4)
    c.line(44,37,A4[0]-44,37);c.setFont('Arial',8);c.setFillColor(colors.HexColor('#526172'))
    c.drawString(44,24,'CP4281 Assignment 3 | 19 October 2026')
    c.drawRightString(A4[0]-44,24,str(doc.page));c.restoreState()

pdf=OUT/'REPORT.pdf'
class ReportDoc(SimpleDocTemplate):
    def afterFlowable(self,flowable):
        if hasattr(flowable,'_toc_key'):
            level,text,key=flowable._toc_level,flowable._toc_text,flowable._toc_key
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=level,closed=False)
            self.notify('TOCEntry',(level,text,self.page,key))
            self.heading_pages[key]={'level':level,'title':text,'page':self.page}
doc=ReportDoc(str(pdf),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=42,bottomMargin=49,title='CP4281 Assignment 3: A Neural Renderer for One Scene',author='',pageCompression=1)
doc.heading_pages={}
doc.multiBuild(story,onFirstPage=footer,onLaterPages=footer)
for filename, expected in [('query_token_orbit.mp4','6b2b723385afc084456695b257c44c3a8836ba7b965b00da990aa84d9c66f2bc'),('film_conv_orbit.mp4','37fcbe96774ae87e4d0bfa9ed858392df7c5d345d32b75cea33bf70f3ba3d563')]:
    src=ROOT/'outputs/orbit_review/e4_media_975549'/filename
    assert hashlib.sha256(src.read_bytes()).hexdigest()==expected
    shutil.copyfile(src,OUT/filename)
    assert hashlib.sha256((OUT/filename).read_bytes()).hexdigest()==expected
record={'report_markdown_sha256':hashlib.sha256((ROOT/'REPORT.md').read_bytes()).hexdigest(),'embedded_images':image_records,'tables':table_count,'display_equations':len(blocks),'table_of_contents':list(doc.heading_pages.values()),'body_alignment':'justified','downloads':False,'installations':False,'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.iterdir()) if p.is_file()}}
(QA/'export_record.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps({'files':record['files'],'image_count':len(image_records),'tables':table_count},indent=2))
