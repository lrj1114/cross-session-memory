import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');B=R.parent/'multi-session-20261031';O=B/'technical-guide';font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
g=json.loads((R/'counted-visits.json').read_text());parking=next(x for x in g if x['session_id']=='20260914_111154' and x['reference_frame']==3686);sheet=Image.new('RGB',(1440,520),'white');d=ImageDraw.Draw(sheet);d.text((15,8),'真实视频自动计数：停车场多帧均检出2个器材（模型结果，未人工真值验收）',font=font,fill='#25394b')
for j,i in enumerate(parking['evidence_frames'][:3]):
 im=Image.open(O/f'fire-real-{parking["session_id"]}-{i}.png').convert('RGB');im.thumbnail((460,330));sheet.paste(im,(15+475*j,70));d.text((15+475*j,415),f'原始帧 {i}；同帧计数 2',font=font,fill='#25394b')
sheet.save(O/'真实视频停车场自动计数.png')
h=json.loads((R/'checkpoint-history.json').read_text());pairs=[(c,v) for c in h for v in c['visits'] if 'alignment_to_first_visit' in v]
if pairs:
 c,v=pairs[0];a=c['visits'][0];m=v['alignment_to_first_visit'];sa=a['session_id'];sb=v['session_id'];ia=m['frame_a'];ib=m['frame_b'];out=Image.new('RGB',(1440,590),'white');d=ImageDraw.Draw(out);d.text((15,8),'跨期共同背景配准：器材检查边界仍不一致，数量变化结论为“不确定”',font=font,fill='#25394b')
 for k,(s,i) in enumerate([(sa,ia),(sb,ib)]):
  im=Image.open(B/'datasets'/s/'rgb'/f'{i:06d}.png').convert('RGB');im.thumbnail((700,394));out.paste(im,(10+k*720,65));d.text((15+k*720,470),f'{s} 帧 {i}',font=font,fill='#25394b')
 d.text((15,520),f'RGB-D内点 {m["inliers"]}；残差中位数 {m["median_error_m"]:.3f}米；不把检测框数当作已验收实物总数',font=font,fill='#25394b');out.save(O/'跨期背景对齐与计数边界.png')
print('static evidence panels created')
