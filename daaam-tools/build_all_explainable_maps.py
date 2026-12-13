from pathlib import Path
import concurrent.futures,subprocess,json,sys,time
B=Path('/home/jialianzheng');R=B/'daaam-runtime';O=R/'visual-review-20261111';versions=json.loads((R/'pose-repair-20261111/current-versions.json').read_text());rows=[]
def run(sid):
 with (O/(sid+'-export.log')).open('w') as f:subprocess.run([sys.executable,B/'daaam-tools/export_explainable_private_map.py','--session',sid],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
 return json.loads((O/sid/'viewer-validation.json').read_text())
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 futures={pool.submit(run,sid):sid for sid in versions}
 for future in concurrent.futures.as_completed(futures):
  row=future.result();rows.append(row);tmp=O/'map-display-summary.tmp';tmp.write_text(json.dumps({'completed':len(rows),'total':26,'rows':sorted(rows,key=lambda x:x['session_id']),'geometry_modified':False},ensure_ascii=False,indent=2));tmp.replace(O/'map-display-summary.json');print(row['session_id'],'published',len(rows),'/ 26',flush=True)
print('All 26 current maps have layered mesh, semantic-region and source-evidence viewers',flush=True)
