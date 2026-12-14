import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');BASE=ROOT.parent/'multi-session-20261031';OUT=BASE/'technical-guide';groups=json.loads((ROOT/'counted-visits.json').read_text());rows=[];font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',14)
for group in groups:
 max_frame=max(group['frames'],key=lambda f:f['count'])['frame_index']
 for i in list(dict.fromkeys([group['reference_frame']]+group['evidence_frames']+[max_frame]))[:4]:
  item=next(r for r in group['frames'] if r['frame_index']==i);im=Image.open(BASE/'datasets'/group['session_id']/'rgb'/f'{i:06d}.png').convert('RGB');draw=ImageDraw.Draw(im)
  for d in item['detections']:
   draw.rectangle(d['box'],outline='#ff2030',width=2);draw.text((d['box'][0],max(0,d['box'][1]-15)),f'ID{d["track_id"]} {d["score"]:.2f}',font=font,fill='#ff2030')
  header=f'{group["session_id"]} 第{i}帧：检测{item["count"]}个候选框（非确认实物数）'
  second='单帧检查：'+('通过' if item['qualified'] else '未通过')+'；整组重复计数等条件：'+('通过，待人工核验' if group['qualified'] else '未通过，数量不确定')
  draw.rectangle([0,0,im.width,48],fill='white');draw.text((4,1),header,font=font,fill='black');draw.text((4,24),second,font=font,fill='black');im.save(OUT/f'fire-real-{group["session_id"]}-{i}.png')
  if i==group['reference_frame']:im.thumbnail((640,360));rows.append((group,im))
sheet=Image.new('RGB',(1280,4*400),'white');draw=ImageDraw.Draw(sheet)
for j,(g,im) in enumerate(rows):
 x=j%2*640;y=j//2*400;sheet.paste(im,(x,y));draw.text((x,y+365),g['group_id']+' count='+str(g['count'])+' qualified='+str(g['qualified']),font=font,fill='black')
sheet.save(ROOT/'count-evidence-contact.jpg')
