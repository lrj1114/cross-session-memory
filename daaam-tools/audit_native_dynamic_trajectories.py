"""Audit native saved trajectory structure. Does not assert semantic/physical correctness."""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('graph');p.add_argument('--output',required=True);a=p.parse_args();d=json.loads(Path(a.graph).read_text());rows=[]
for node in d['nodes']:
 attrs=node.get('attributes',{});points=attrs.get('trajectory_positions',[]);stamps=attrs.get('trajectory_timestamps',[])
 if not points and not stamps:continue
 finite=all(isinstance(v,(int,float)) and math.isfinite(v) for pt in points for v in pt)
 displacement=max((sum((float(pt[i])-float(points[0][i]))**2 for i in range(3))**.5 for pt in points),default=0)
 rows.append({'node_id':node['id'],'position_count':len(points),'timestamp_count':len(stamps),'equal_lengths':len(points)==len(stamps),'finite_positions':finite,'timestamps_nondecreasing':all(stamps[i]<=stamps[i+1] for i in range(len(stamps)-1)),'max_displacement_from_first_m':displacement,'first_stamp':stamps[0] if stamps else None,'last_stamp':stamps[-1] if stamps else None})
result={'graph':a.graph,'native_nodes_with_saved_trajectory':len(rows),'structural_validation_only':True,'dynamic_accuracy_validated':False,'trajectories':rows};Path(a.output).write_text(json.dumps(result,indent=2));print('Native nodes with saved trajectories:',len(rows))
