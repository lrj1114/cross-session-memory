from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageOps
ROOT=Path('/home/jialianzheng/park-memory');OUT=ROOT/'artifacts/online/static-campus-people-20261118'
base=json.load(open(ROOT/'artifacts/online/static-campus-departure-signs-20261117/extended-source-data.json'))
manifest={r['observation_id']:r for r in json.load(open(ROOT/'artifacts/online/static-campus-20261117/appearance-records.json'))}
rows=[{**o,'appearance':manifest.get(o['id'],{})} for o in base['observations'] if o['category']=='人员']
(OUT/'review-candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
for start in range(0,len(rows),24):
 sheet=Image.new('RGB',(1280,6*225),'white');draw=ImageDraw.Draw(sheet)
 for n,r in enumerate(rows[start:start+24]):
  x=n%4*320;y=n//4*225;a=r['appearance'];path=a.get('source_rgb');bbox=a.get('pixel_bbox')
  draw.text((x+4,y+2),f"{start+n+1:03d} {r['session_id']} {r['id'][-8:]}",fill='black')
  if path and Path(path).is_file():
   image=Image.open(path).convert('RGB');marked=image.copy()
   if bbox:ImageDraw.Draw(marked).rectangle(bbox,outline='cyan',width=2)
   sheet.paste(marked.resize((240,135)),(x,y+20))
   if bbox:
    crop=image.crop(bbox);crop.thumbnail((78,170));sheet.paste(crop,(x+241,y+20))
   draw.text((x+3,y+162),f"frame {a.get('source_frame')} bbox {bbox}",fill='black')
  else:draw.text((x+5,y+25),'NO IMAGE',fill='red')
  draw.text((x+3,y+182),r.get('description','')[:45],fill='black')
 sheet.save(OUT/f'review-{start//24+1:02d}.jpg',quality=94)
print('candidates',len(rows),'pages',(len(rows)+23)//24)
