"""Audit display estimates against saved inputs; does not benchmark pose accuracy."""
import hashlib
import json
from pathlib import Path
from park_memory.raw_comparison import RawComparison

ROOT=Path(__file__).resolve().parents[1]
comparison=RawComparison(ROOT/'artifacts/online')
comparison.status()
archive=comparison.archives['new']
sources=[archive.folder/name for name in ['timeline.ndjson','frames.ndjson','live.sqlite3']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in sources}
manifest=comparison.playback_manifest();samples={}
for frame in [626,717,1725,5900]:
    at=manifest['timeline'][frame]['time']+.000001
    state=comparison.state(at)['runs']['new']
    assert state['camera'] is None and state['camera_estimate'] and state['localization']['status']=='unlocalized'
    samples[frame]=dict(camera=state['camera'],estimate=state['camera_estimate'],original_status=state['localization']['status'])
assert before=={str(p):sha(p) for p in sources}
result=dict(summary=manifest['runs']['new']['motion_summary'],samples=samples,source_sha256=before,
    source_unchanged=True,models_run=False,implementation_sha256=sha(ROOT/'src/park_memory/replay_odometry.py'),
    limitations='Rigid fit residual verifies historical coordinate recovery only; it does not measure subsequent pose accuracy. Estimates may drift until map reacquisition.')
out=ROOT/'artifacts/map-review/odometry-display-audit.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('saved actual-run read-only audit',out)
