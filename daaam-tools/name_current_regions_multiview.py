"""Broad candidate scene names from real multi-view RGB, not official geographic names."""
from pathlib import Path
from collections import Counter
import json,base64,io,hashlib
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from daaam.utils.embedding import CLIPHandler
B=Path('/home/jialianzheng/daaam-runtime');O=B/'entity-memory-20261112';V=B/'visual-review-20261111';G=B/'multi-session-20261031/technical-guide';versions=json.loads((B/'pose-repair-20261111/current-versions.json').read_text());out=O/'region-names';out.mkdir(exist_ok=True)
classes=[('建筑入口／大厅','a photo of an indoor building entrance lobby with glass doors and reception'),('室内走廊','a photo of an indoor corridor or hallway'),('道路及停车区域','a photo of an outdoor road or parking area with parked vehicles'),('室外步道及绿化','a photo of an outdoor pedestrian walkway with plants and trees'),('室外广场及建筑外立面','a photo of an outdoor courtyard plaza in front of a building'),('楼梯或坡道','a photo of stairs or a sloping ramp'),('室内办公或服务区域','a photo of an indoor office or service room with furniture'),('室外设备及围挡区域','a photo of an outdoor utility area with equipment and fences')]
entries=[];framekeys={}
for sid,version in sorted(versions.items()):
 d=json.loads((V/sid/'map-evidence.json').read_text());data=Path(version['dataset']);P=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);tree=cKDTree(d['places']['xyz']);distance,near=tree.query(P[:,:3,3]);assigned=np.array(d['places']['region'])[near]
 for r in d['regions']:
  ix=np.flatnonzero((assigned==r['id'])&(distance<=3));chosen=[]
  if len(ix):
   chosen=list(dict.fromkeys(int(ix[min(len(ix)-1,int(q*(len(ix)-1)))]) for q in [.15,.5,.85]))
  samples=[]
  for fi in chosen:
   key=(sid,fi);framekeys[key]=str(data/'rgb'/f'{fi:06d}.png');samples.append({'session_id':sid,'frame':fi,'source_rgb':framekeys[key],'distance_to_region_place_m':float(distance[fi]),'selection':'15/50/85 percentiles of camera frames nearest assigned region place within 3m in 3D'})
  entries.append({'session_id':sid,'region_id':r['id'],'region_number':r['name'].split()[-1],'samples':samples,'source_region_id':r['id'],'source_dataset':version['dataset'],'official_name':None,'name_status':'multiview_scene_candidate_not_human_verified','boundary_verified':False})
clip=CLIPHandler(model_name='ViT-B-16',pretrained=str(B/'models/clip-verified/ViT-B-16-state.pt'),device='cuda:0');text=clip.extract_text_features([prompt for _,prompt in classes],batch_size=16);text/=np.linalg.norm(text,axis=1,keepdims=True);keys=list(framekeys);features=[]
for k in range(0,len(keys),32):
 features.extend(clip.extract_image_features([Image.open(framekeys[x]).convert('RGB') for x in keys[k:k+32]],batch_size=32));print('scene frames',min(k+32,len(keys)),len(keys),flush=True)
features=np.asarray(features);features/=np.linalg.norm(features,axis=1,keepdims=True);scores=features@text.T;bykey={key:score for key,score in zip(keys,scores)}
def jpeg(path,size):
 im=Image.open(path).convert('RGB');im.thumbnail(size);b=io.BytesIO();im.save(b,format='JPEG',quality=78);return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
terms=[('车辆',['car','sedan','vehicle','truck']),('门及出入口',['door','gate','entrance']),('植物及绿化',['plant','tree','palm','planter']),('标识牌',['sign','poster']),('柱体',['pillar','column']),('窗',['window']),('消防器材',['extinguisher','hydrant']),('座椅',['chair','bench'])]
for e in entries:
 ss=[]
 for sample in e['samples']:
  score=bykey[sample['session_id'],sample['frame']];rank=np.argsort(-score);sample['scene_candidate']=classes[int(rank[0])][0];sample['clip_cosine']=float(score[rank[0]]);sample['top2_gap']=float(score[rank[0]]-score[rank[1]]);sample['thumbnail']=jpeg(sample['source_rgb'],(240,135));name=f'区域原帧-{e["session_id"]}-{sample["frame"]:06d}.json';sample['frame_url']=name;(G/name).write_text(json.dumps({'session_id':e['session_id'],'frame':sample['frame'],'source_rgb':sample['source_rgb'],'image':jpeg(sample['source_rgb'],(640,360))},ensure_ascii=False));ss.append(score)
 old=json.loads((V/e['session_id']/'map-evidence.json').read_text());region=next(r for r in old['regions'] if r['id']==e['region_id']);descriptions=' '.join(o['description'].lower() for o in old['objects'] if o['region']==e['region_id']);objects=[label for label,words in terms if any(word in descriptions for word in words)]
 if ss:
  mean=np.mean(ss,axis=0);winner=int(np.argmax(mean));votes=Counter(s['scene_candidate'] for s in e['samples']);mixed=len(votes)>1;e['candidate_name']=classes[winner][0]+'（候选）';e['scene_votes']=dict(votes);e['mixed_scene_evidence']=mixed;e['overview']='按'+str(len(ss))+'张空间关联的原始画面抽样，本区场景更接近“'+classes[winner][0]+'”。'+('不同画面的场景预测不一致，可能存在视野跨区或分区混合，需要核对边界。' if mixed else '所选画面的粗场景预测一致，尚未人工核对区域边界。')+('关联的自动对象描述包含'+'、'.join(objects[:5])+'；这些描述仍可能识别或归属错误。' if objects else '当前没有足够可靠的对象类型支持进一步概括。')
 else:e.update(candidate_name='待补画面区域（候选）',scene_votes={},mixed_scene_evidence=None,overview='未选到距离所属小地点3米以内的拍摄位置，暂不根据对象文字猜测场景。')
 e['method']='CLIP ViT-B/16 zero-shot classification of 8 broad scene types on 3 spatially associated original RGB views; mean cosine ranking, not a probability; deterministic scene+object-evidence overview';e['formal_name_status']='未确认：需要清楚标牌、平面图或现场核对';e['sample_scope']='Sparse views do not cover every place in a region; candidate only'
manifest={'version':'2026-11-12','recordings':26,'regions':len(entries),'unique_rgb_frames':len(keys),'named_candidates':sum(bool(e['samples']) for e in entries),'official_names':0,'human_verified_names':0,'feature_model':'CLIP ViT-B/16','new_llm_calls':0,'real_rgb_multiview':True}
(out/'region-names.json').write_text(json.dumps({'manifest':manifest,'regions':entries},ensure_ascii=False));(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
for sid in versions:
 p=V/sid/'map-evidence.json';d=json.loads(p.read_text());by={e['region_id']:e for e in entries if e['session_id']==sid}
 for r in d['regions']:r['naming']=by[r['id']]
 p.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
# Evidence contact sheet for visual review of default Sep14 regions, not fabricated scene images.
subset=[e for e in entries if e['session_id']=='20260914_111154'];sheet=Image.new('RGB',(1200,len(subset)*250),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
for i,e in enumerate(subset):
 draw.text((5,i*250),e['region_number']+' '+e['candidate_name'],font=font,fill='black')
 for j,s in enumerate(e['samples']):
  im=Image.open(s['source_rgb']).convert('RGB');im.thumbnail((390,210));sheet.paste(im,(j*400,i*250+28));draw.text((j*400,i*250+225),'帧'+str(s['frame'])+' '+s['scene_candidate'],font=font,fill='black')
sheet.save(out/'20260914区域候选名与原图.jpg');print(json.dumps(manifest,ensure_ascii=False),flush=True)
