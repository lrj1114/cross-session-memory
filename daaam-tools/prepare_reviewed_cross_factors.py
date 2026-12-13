"""Build experimental factors from reviewed entrance/road/return searches. Not automatic promotion."""
from pathlib import Path
import json,numpy as np
import argparse
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();root=args.root;allanchors=[]
for n in ['entrance','road','return']:
 d=json.loads((root/f'cross-{n}/anchors.json').read_text());assert d['completed'];allanchors+=d['anchors']
best={}
for e in allanchors:
 i=e['target_frame']
 if i not in best or e['inliers']>best[i]['inliers']:best[i]=e
zero=best[0];Q0=np.array(zero['target_pose_in_reference']);fit=[];held=[]
for i,e in sorted(best.items()):
 if i==0:continue
 # A relative pose measured via reference-map re-localization, NOT a same-session direct loop.
 T=np.linalg.inv(np.array(e['target_pose_in_reference']))@Q0
 row={'a':0,'b':i,'T_b_a':T.tolist(),'inliers':e['inliers'],'median_3d_error_m':max(.1,e['median_3d_error_m']), 'reference_frame':e['reference_frame'],'constraint_source':'cross_session_dual_depth_relocalization','reference_dataset':d['reference'],'target_depth_verified':True}
 (fit if i%40==0 else held).append(row)
for name,rows in [('cross-fit',fit),('cross-heldout',held)]:
 (root/(name+'.json')).write_text(json.dumps({'method':'Cross-session RGB-D background re-localization into estimated Aug27 map, not surveyed constraints','edges':rows,'reference_anchor_frame':zero['reference_frame'],'limits':['Reference global drift may transfer into this candidate','Held-out target frames share reference map; not independent ground truth']},indent=2))
print('fit',len(fit),'held',len(held),'target indices',sorted(best))
