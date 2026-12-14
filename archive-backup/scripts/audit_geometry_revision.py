"""Evidence and physical consistency audit for the separate RGB-D revision."""
import hashlib,json
from pathlib import Path
import numpy as np
from park_memory.raw_comparison import RawComparison

ROOT=Path(__file__).resolve().parents[1];v=RawComparison(ROOT/'artifacts/online');v.status();m=v.playback_manifest();a=v.archives['new']
revision=a.geometry_revision;assert revision and revision['report']['total_frames']==5935
report=revision['report'];out=ROOT/'artifacts/map-review/geometry-repair';out.mkdir(exist_ok=True)
previous=json.loads((ROOT/'artifacts/map-review/entities-route/source-audit.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
unchanged=all(sha(p)==value for p,value in previous['source_sha256'].items());assert unchanged
assert revision['future_frames_used'] and not report['query_pose_files_used']
original=m['runs']['new']['display_trajectory'];refined=m['runs']['new']['refined_trajectory'];times=np.array([r['time'] for r in refined])
def positions(rows):return np.array([r['position'] if r['position'] is not None else [np.nan]*3 for r in rows])
before=positions(original);after=positions(refined);jumps={}
for fid in [1281,1391,1771,2654,3954,4024]:
    old=float(np.linalg.norm(before[fid]-before[fid-1]));new=float(np.linalg.norm(after[fid]-after[fid-1]));dt=times[fid]-times[fid-1]
    assert new<4*dt+.1
    jumps[fid]=dict(original_step_m=old,refined_step_m=new,sensor_interval_s=float(dt),refined_speed_m_s=new/dt)
samples={}
for fid in [0,264,555,626,1725,2595,5934]:
    state=v.state(times[fid]+.000001)['runs']['new'];aa=state['frame']['annotations']
    samples[fid]=dict(original_camera=state['camera'],refined_camera=state['refined_camera'],
        frame_targets=len(aa),measured_world_targets=sum(a['map_status']=='located' for a in aa),
        reconstructed_targets=sum(a.get('refined_map_position') is not None for a in aa),
        depth_filtered=sum(a['map_status']=='depth_unavailable' for a in aa))
assert samples[264]['measured_world_targets']==2 and samples[264]['depth_filtered']==5
assert samples[5934]['reconstructed_targets']==7 and samples[5934]['original_camera'] is None
assert samples[626]['original_camera'] is None and samples[626]['refined_camera'] is not None
last=v.state(times[-1])['runs']['new'];entities=last['entities'];mapped=sum(e.get('refined_map_position') is not None for e in entities)
result=dict(report=report,former_jumps=jumps,samples=samples,total_records=len(entities),reconstructed_records=mapped,
    original_identity_supported_locations=last['counts']['localized_entities'],
    depth_filtered_records=sum(e['map_status']=='depth_unavailable' for e in entities),
    original_source_sha256=previous['source_sha256'],original_sources_unchanged=unchanged,
    geometry_revision_path=str(v.config['geometry_revision']),geometry_revision_sha256=sha(v.config['geometry_revision']),
    limitation='Retrospective geometry and map consistency checks, not independently labelled absolute accuracy. Failed RGB-D intervals remain missing, with a labelled last-known marker.')
(out/'source-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['total_records','reconstructed_records','depth_filtered_records','former_jumps','original_sources_unchanged']},ensure_ascii=False,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].plot(before[:,0],before[:,1],color='#aa772c',alpha=.6,label='Original accepted + odometry display')
axes[0].plot(after[:,0],after[:,1],color='#087f83',lw=2,label='RGB-D pose graph revision')
axes[0].axis('equal');axes[0].set(xlabel='Map X (m)',ylabel='Map Y (m)',title='Measured geometry before / after refinement');axes[0].legend(fontsize=8)
old_speed=np.linalg.norm(np.diff(before,axis=0),axis=1)/np.diff(times);new_speed=np.linalg.norm(np.diff(after,axis=0),axis=1)/np.diff(times)
axes[1].plot(times[1:],old_speed,color='#aa772c',alpha=.6,label='Original display');axes[1].plot(times[1:],new_speed,color='#087f83',label='Refined')
axes[1].set(xlabel='Source time (s)',ylabel='Apparent speed (m/s)',title='Coordinate jumps versus continuous motion',yscale='symlog');axes[1].legend()
fig.tight_layout();fig.savefig(out/'geometry-comparison.png',dpi=160)
print('saved evidence audit and figure',out,flush=True)
