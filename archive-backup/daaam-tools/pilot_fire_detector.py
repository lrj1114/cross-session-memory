import json,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import torch
from fire_detector import FireDetector
R=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');B=R.parent/'multi-session-20261031';R.mkdir(exist_ok=True)
frames=[('20260827_151638',1079),('20260911_151539',266),('20260911_151539',5618),('20260914_111154',3620),('20260914_111154',3663),('20260914_111154',4000)]
m=FireDetector();rows=[];start=time.monotonic()
for s,i in frames:
 im=Image.open(B/'datasets'/s/'rgb'/f'{i:06d}.png').convert('RGB');d,dt=m.detect([im]);row=dict(session_id=s,frame_index=i,detections=d[0],model_s=dt);rows.append(row);print(json.dumps(row),flush=True)
 draw=ImageDraw.Draw(im)
 for q in d[0]:draw.rectangle(q['box'],outline='red',width=2);draw.text(q['box'][:2],q['concept']+' %.2f'%q['score'],fill='red')
 im.thumbnail((760,430));im.save(R/f'pilot-{s}-{i}.jpg')
(R/'pilot.json').write_text(json.dumps(dict(rows=rows,elapsed_s=time.monotonic()-start,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20),indent=2));sheet=Image.new('RGB',(1520,3*460),'white');draw=ImageDraw.Draw(sheet)
for j,r in enumerate(rows):
 im=Image.open(R/f'pilot-{r["session_id"]}-{r["frame_index"]}.jpg');x=j%2*760;y=j//2*460;sheet.paste(im,(x,y));draw.text((x,y+430),r['session_id']+' frame '+str(r['frame_index'])+' count='+str(len(r['detections'])),fill='black')
sheet.save(R/'pilot-contact.jpg')
