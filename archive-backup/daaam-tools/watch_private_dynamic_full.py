"""Bounded publication of one already-started full-recording dynamic validation."""
import json, time, shutil, argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path('/home/jialianzheng/daaam-runtime')
O=R/'private-dynamics-20261107'
parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,default=O/'full-20260814_094002');parser.add_argument('--prefix',default='原生动态整期');args=parser.parse_args()
P=args.run_dir
G=R/'multi-session-20261031/technical-guide'
deadline=time.monotonic()+7300
while True:
    d={'stage':'starting','native_dynamics_enabled':True,'dynamic_accuracy_validated':False}
    try:
        if (P/'status.json').exists():d.update(json.loads((P/'status.json').read_text()))
        if (P/'map/progress.json').exists():d['progress']=json.loads((P/'map/progress.json').read_text())
        if d['stage']=='complete':
            result=json.loads((P/'result.json').read_text())
            audit=json.loads((P/'native-dynamic-trajectories.json').read_text())
            d['result']={k:result.get(k) for k in ['input_frames','frame_counts_passed','native_fused_inputs','main_loop_fps','mapping_process_wall_s_including_model_initialization']}
            d['native_trajectory_count']=audit['native_nodes_with_saved_trajectory']
            assert all(t['equal_lengths'] and t['finite_positions'] and t['timestamps_nondecreasing'] for t in audit['trajectories'])
            shutil.copy2(P/'map/map-viewer.html',G/(args.prefix+'地图.html'))
            shutil.copy2(P/'native-dynamic-trajectories.json',G/(args.prefix+'轨迹.json'))
            d['map_url']=args.prefix+'地图.html'
        if time.monotonic()>deadline and d['stage'] not in ['complete','failed']:d.update(stage='watch_timeout',error='Bounded publication deadline reached; inspect full-session.log')
        d['published_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        p=G/(args.prefix+'状态.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(p)
        if d['stage'] in ['complete','failed','watch_timeout']:break
    except (OSError,ValueError):pass
    time.sleep(10)
