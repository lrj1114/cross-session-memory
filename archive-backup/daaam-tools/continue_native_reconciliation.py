"""Finite native Khronos backend experiment after the existing full-frame audit."""
import json,subprocess,time
from pathlib import Path
R=Path('/home/jialianzheng/daaam-runtime/integrity-fix-20261105');O=R/'native-reconciliation300';O.mkdir(exist_ok=True)
def save(**kw):
 p=O/'continuation-status.json';p.write_text(json.dumps(dict(updated_unix=time.time(),**kw),ensure_ascii=False,indent=2))
save(stage='waiting_full8213',completed=False)
deadline=time.time()+1200
while True:
 d=json.loads((R/'full8213/status.json').read_text())
 if d['stage'] in ('finished','failed'):break
 if time.time()>deadline:save(stage='failed',completed=False,error='preceding full audit timeout');raise SystemExit(1)
 time.sleep(5)
save(stage='running_native_backend',completed=False)
r=subprocess.run(['/home/jialianzheng/.venvs/daaam/bin/python','-u','/home/jialianzheng/daaam-tools/run_integrity_experiment.py','--frames','300','--dynamic','--reconcile','--output',str(O)])
d=json.loads((O/'status.json').read_text());files=[str(p.relative_to(O)) for p in O.rglob('*') if p.name in ('object_changes.csv','background_changes.csv','final.4dmap')]
save(stage='finished' if r.returncode==0 and d.get('completed') else 'failed',completed=bool(d.get('completed')),experiment_status=d,change_evidence_artifacts=files,quality_verified=False)
(O/'运行结果.md').write_text('# 原生变化协调后端实验结果\n\n'+json.dumps(json.loads((O/'continuation-status.json').read_text()),ensure_ascii=False,indent=2)+'\n\n流程运行、结构文件产生不等于真实变化准确性验收。\n')
