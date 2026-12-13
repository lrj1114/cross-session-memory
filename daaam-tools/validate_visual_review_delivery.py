"""Validate display/evidence delivery; never certify reconstruction accuracy."""
from pathlib import Path
import json,hashlib,re,urllib.request,urllib.parse,subprocess
import numpy as np
B=Path('/home/jialianzheng');R=B/'daaam-runtime';V=R/'visual-review-20261111';G=R/'multi-session-20261031/technical-guide';P=R/'progress-report-20261111'
versions=json.loads((R/'pose-repair-20261111/current-versions.json').read_text());totals=dict(regions=0,places=0,clustered_places=0,unclustered_places=0,objects=0);photos=0
for sid,version in versions.items():
 d=json.loads((V/sid/'map-evidence.json').read_text());m=d['meta'];assert m['dataset']==version['dataset'] and m['map_root']==version['map_root'];assert m['display_only'] and m['no_geometry_refusion'];assert not m['quality']['absolute_accuracy_accepted'];assert m['display_vertices']<=m['original_vertices'];f=np.asarray(d['mesh']['f']);assert f.min()>=0 and f.max()<len(d['mesh']['v']);assert len(d['places']['xyz'])==m['places'];ids=set(r['id'] for r in d['regions']);assert all(not x or x in ids for x in d['places']['region']);assert sum(bool(x) for x in d['places']['region'])==m['clustered_places']
 for region in d['regions']:assert d['places']['region'].count(region['id'])==region['places']
 evidence=[o for o in d['objects'] if o.get('frame_url')];assert len(set(o['id'] for o in d['objects']))==len(d['objects'])
 for o in evidence:assert (G/o['frame_url']).is_file() and not o['crop_is_segmentation'];photos+=1
 sample=evidence[0];photo=json.loads((G/sample['frame_url']).read_text());assert photo['frame']==sample['frame'];assert sid in sample['frame_url'];assert photo['image'].startswith('data:image/jpeg');assert (G/('全期地图-'+sid+'.html')).is_file()
 for key in totals:totals[key]+=m[key]
assert totals==dict(regions=212,places=66713,clustered_places=63828,unclustered_places=2885,objects=20865)
c=json.loads((V/'candidate-browser-data.json').read_text());assert len(c['observations'])==2132 and len(c['pairs'])==1147 and len(c['strict'])==2;assert c['manifest']['human_confirmed_identities']==0 and c['manifest']['new_memory_updates']==0;assert all(not p['geometry_verified'] and not p['identity_verified'] for p in c['pairs']);assert all((G/o['photo']).is_file() for o in c['observations'])
dyn=json.loads((V/'dynamic-inline.json').read_text())['payload'];native=json.loads((R/'private-dynamics-20261107/verified-projection-records.json').read_text());assert dyn['records']==native and len(native)==11 and len(dyn['frames'])==81 and not dyn['missing_positions_interpolated'];by={r['frame']:r for r in native};assert all(f['record']==by.get(f['frame']) for f in dyn['frames'])
report=P/'DAAAM与LT-Mem当前进展汇报.html';html=report.read_text();assert len(re.findall('<section class="page"',html))==15;assert '<iframe' not in html and '<script src=' not in html
urls=['DAAAM与LT-Mem当前进展汇报.html','动态跟踪直观演示.html','26期语义与地点聚合.html','26期对象证据与候选检索.html','全期地图-20260914_111154.html'];statuses={}
for name in urls:
 with urllib.request.urlopen('http://127.0.0.1:8766/guide/'+urllib.parse.quote(name),timeout=20) as response:assert response.status==200;statuses[name]=response.status
node='/home/jialianzheng/.vscode-server/cli/servers/Stable-a717861c07586a53d83b80d742cd3f59b20a6273/server/node';tests={}
for test in ['test_teacher_progress_report.cjs','test_explainable_map.cjs','test_candidate_browser.cjs']:
 result=subprocess.run([node,str(B/'daaam-tools'/test)],capture_output=True,text=True,timeout=60);assert result.returncode==0,result.stderr;tests[test]=result.stdout.strip()
receipt={'sections':15,'recordings':26,'frames':168987,'source_manifest':'report-evidence.json','aggregation':totals,'source_photos_linked':photos,'dynamic_actual_frames':81,'dynamic_native_positions':11,'appearance_pairs':1147,'strict_groups':2,'human_confirmed_identities':0,'http_delivery':statuses,'interaction_checks':tests,'interaction_check_scope':'Node VM DOM/canvas substitutes, not full browser click automation','real_browser_previews':['动态联动预览.png','语义聚合预览.png','新版地图二维预览.png'],'browser_limit':'Firefox rendered screenshots visually inspected; screenshot process shutdown exceeded timeout. Headless WebGL unavailable; default 2D rendering works. Optional Mesh3D not validated in this headless browser.','report_sha256':hashlib.sha256(report.read_bytes()).hexdigest(),'no_new_reconstruction_or_model_inference':True,'new_work':'Display exports and appearance retrieval from cached features only; no LT-Mem identity updates or accuracy certification'}
(V/'delivery-validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2));(P/'delivery-validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2));print(json.dumps(receipt,ensure_ascii=False,indent=2))
