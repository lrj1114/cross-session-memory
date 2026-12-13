from pathlib import Path
import subprocess,sys,time,json
B=Path('/home/jialianzheng');R=B/'daaam-runtime/pose-repair-20261111';T=B/'daaam-tools';deadline=time.monotonic()+7200
while not (R/'current-versions.json').exists():
 subprocess.run([sys.executable,T/'publish_pose_repair_report.py'],check=True)
 if time.monotonic()>deadline:raise TimeoutError('Wait for all five full maps expired')
 time.sleep(30)
subprocess.run([sys.executable,T/'publish_pose_repair_report.py'],check=True)
subprocess.run([sys.executable,T/'audit_all_private_maps.py','--versions',R/'current-versions.json','--output',R/'quality'],check=True)
s=json.loads((R/'quality/summary.json').read_text());assert len(s['sessions'])==26 and all(r['input_integrity_passed'] and r['full_mapping_exit_and_counts_passed'] and r['geometry_consistency_screen_passed'] for r in s['sessions']), 'One or more current maps failed internal screening'
print('26 current versions passed internal geometry screening; independent acceptance remains pending',flush=True)
