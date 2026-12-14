import json
from pathlib import Path
import numpy as np
import spark_dsg as sd
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
B=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031'); O=Path('/home/jialianzheng/daaam-runtime/improvements-20261102/region-naming')
s='20260914_111154';g=sd.DynamicSceneGraph.load(str(B/'semantics'/s/'clustered_dsg_with_summaries.json'));ps=list(g.get_layer('TRAVERSABILITY').nodes); rooms=list(g.get_layer('ROOMS').nodes); parents={int(c):str(r.id) for r in rooms for c in r.children()}; poses=np.loadtxt(B/'datasets'/s/'pose/poses.txt').reshape(-1,4,4);ds,ix=cKDTree([p.attributes.position[:2] for p in ps]).query(poses[:,:2,3]);assigned=np.array([parents.get(ps[i].id.value,'') for i in ix]);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);sheet=Image.new('RGB',(1200,7*260),'white');draw=ImageDraw.Draw(sheet);out=[]
for j,r in enumerate(rooms):
 rid=str(r.id); inds=np.flatnonzero((assigned==rid)&(ds<=3)); chosen=[]
 if len(inds):
  for q in [.15,.5,.85]:
   i=int(inds[min(len(inds)-1,int(q*len(inds)))]);chosen.append(i); im=Image.open(B/'datasets'/s/'rgb'/f'{i:06d}.png'); im.thumbnail((395,220));x=len(chosen)-1;sheet.paste(im,(x*400,j*260));draw.text((x*400,j*260+220),f'{rid} frame {i} dist {ds[i]:.2f}m',font=font,fill='black')
 out.append(dict(session_id=s,region_id=rid,frames=chosen,distances_m=[float(ds[i]) for i in chosen],num_places=len(r.children()),matched_camera_frames=len(inds)))
sheet.save(O/'20260914-region-views.jpg');(O/'view-selection.json').write_text(json.dumps(out,indent=2))
