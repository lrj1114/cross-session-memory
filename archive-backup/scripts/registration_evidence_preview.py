"""Make a traceable contact sheet for the largest held-out discrepancies."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--joint-name',default='joint-no-local');a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text());v=json.loads((a.root/a.joint_name/'validation.json').read_text());selected=sorted(v['sessions'],key=lambda s:s['max_m'] or 0,reverse=True)[:4];canvas=Image.new('RGB',(1000,310*len(selected)),'white');draw=ImageDraw.Draw(canvas);evidence=[]
for row,s in enumerate(selected):
 e=max(s['checks'],key=lambda e:e['error_m']);draw.text((8,row*310+5),f"{s['session_id']}: held-out residual {e['error_m']:.2f}m (NOT surveyed error)",fill='black');evidence.append({'checked_session':s['session_id'],**e})
 for col,(sid,i) in enumerate([(e['a'],e['reference_frame']),(e['b'],e['target_frame'])]):
  with Image.open(Path(m['sessions'][sid]['dataset'])/'rgb'/f'{i:06d}.png') as im:
   im=im.convert('RGB');im.thumbnail((490,265));canvas.paste(im,(col*500,row*310+40))
  draw.text((col*500+5,row*310+22),f'{sid} frame {i}',fill='black')
canvas.save(a.root/'difficult-background-pairs.jpg');(a.root/'difficult-background-pairs.json').write_text(json.dumps(evidence,indent=2))
