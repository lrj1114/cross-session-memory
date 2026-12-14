"""Validate source-to-picture correspondence and API boundaries, not semantic accuracy."""
import json,sys,requests
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path('/home/jialianzheng');ROOT=BASE/'daaam-runtime/view-quality-20261105';d=json.loads((ROOT/'views.json').read_text());s=requests.Session();s.trust_env=False;url='http://127.0.0.1:8766';errors=[]
manifest=json.loads((BASE/'daaam-runtime/ltmem-integration-20261105/current/manifest.json').read_text());expected_count=manifest['eligible_static_fragments'];assert len(d['records'])==expected_count
for key,v in d['records'].items():
 with Image.open(v['source_rgb']) as im:
  x0,y0,x1,y1=v['context_bbox'];assert 0<=x0<x1<=im.width and 0<=y0<y1<=im.height
  expected=np.asarray(im.convert('RGB').crop((x0,y0,x1,y1)),dtype=float)
  with Image.open(v['context_path']) as crop:
   actual=np.asarray(crop.convert('RGB'),dtype=float);assert expected.shape==actual.shape
   mae=float(np.abs(expected-actual).mean());assert mae<8,(key,mae);errors.append(mae)
  if v['proposal_accepted']:
   m=np.asarray(Image.open(v['segmentation_mask_path']))>0;assert m.shape==(im.height,im.width);assert m.any();yy,xx=np.where(m);assert v['segmentation_bbox']==[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
for key in ['20260827_151638:O(371)','20260911_151539:O(400)']:
 h=s.get(url+'/api/lifelong/history',params={'object_id':key});h.raise_for_status();v=next(x for x in h.json()['observations'] if x['id']==key);assert v['context_available'] and v['display_view']['proposal_accepted']
 for kind in ['context','segmentation']:
  r=s.get(url+'/api/lifelong/evidence',params={'observation_id':key,'kind':kind});r.raise_for_status();assert r.headers['Content-Type'].startswith('image/jpeg')
for key,kind in [('unknown','context'),('20260827_151638:O(371)','../../etc/passwd')]:
 r=s.get(url+'/api/lifelong/evidence',params={'observation_id':key,'kind':kind});assert r.status_code==400
p=s.get(url+'/guide/跨期实体记忆.html');p.raise_for_status();html=p.content.decode('utf-8');assert '旧几何裁剪（仅用于诊断' in html;Path('/tmp/lifelong-page.js').write_text(html.split('<script>')[1].split('</script>')[0]);report={'checked_observations':expected_count,'source_crop_pixel_mae_max':max(errors),'accepted_mask_proposals':sum(v['proposal_accepted'] for v in d['records'].values()),'both_reported_cases_have_new_2d_proposal':True,'http_images_passed':True,'invalid_routes_rejected':True,'semantic_accuracy_verified':False,'identity_recomputed':False};(ROOT/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
