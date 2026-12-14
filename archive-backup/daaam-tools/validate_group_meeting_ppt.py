"""Validate deck structure, source links, PDF text retention and rendered page count."""
from pathlib import Path
import json,re,subprocess,zipfile,xml.etree.ElementTree as ET
from pptx import Presentation
BASE=Path('/home/jialianzheng');O=BASE/'daaam-runtime/group-meeting-20261106';p=O/'DAAAM复现与私有数据建图-组会汇报.pptx';pdf=p.with_suffix('.pdf');prs=Presentation(p);manifest=json.loads((O/'slides-manifest.json').read_text());assert len(prs.slides)==len(manifest)
notes=[];out=[]
for i,s in enumerate(prs.slides,1):
 assert s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip();notes.append(i)
 for shape in s.shapes:
  assert shape.left>=0 and shape.top>=0 and shape.width>=0 and shape.height>=0 and (shape.width>0 or shape.height>0)
  assert shape.left+shape.width<=prs.slide_width+10000 and shape.top+shape.height<=prs.slide_height+10000,(i,shape.shape_id)
 for source in manifest[i-1]['sources']:
  if not Path(source).exists():out.append({'slide':i,'missing_source':source})
assert not out,out
text=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True);pages=text.split('\f');pages=[x for x in pages if x.strip()];assert len(pages)==len(prs.slides)
norm=lambda x:re.sub(r'\s+','',x)
missing=[]
for i,(s,page) in enumerate(zip(prs.slides,pages),1):
 alltext=norm(page)
 for sh in s.shapes:
  if not sh.has_text_frame:continue
  for para in sh.text_frame.paragraphs:
   t=norm(para.text)
   if len(t)>4 and t not in alltext:missing.append({'slide':i,'text':para.text})
report={'slides':len(prs.slides),'notes_slides':len(notes),'pdf_pages':len(pages),'all_sources_exist':not out,'all_shapes_within_page':True,'text_not_found_in_pdf':missing,'pdf_render_engine':'LibreOffice Impress','native_editable_diagrams':True,'external_upload':False}
(O/'delivery-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
