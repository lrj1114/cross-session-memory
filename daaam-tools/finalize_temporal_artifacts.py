"""Build final time-aware index, lightweight videos and interactive map after all sessions finish."""
import sys,time,json,subprocess,os
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');TOOLS=Path('/home/jialianzheng/daaam-tools')
while not (ROOT/'semantics-ready.json').exists():time.sleep(5)
subprocess.run([sys.executable,str(TOOLS/'merge_temporal_dsg.py')],check=True)
subprocess.run([sys.executable,str(TOOLS/'build_temporal_scene_index.py')],check=True)
(ROOT/'videos').mkdir(exist_ok=True)
for s in json.loads((ROOT/'temporal-index/sessions.json').read_text()):
 name=s['session_id'];data=ROOT/'datasets'/name;ts=json.loads((data/'timestamps.json').read_text());listing=ROOT/'videos'/(name+'.ffconcat');lines=['ffconcat version 1.0']
 for i,t in enumerate(ts):
  lines.append("file '"+str(data/'rgb'/f'{i:06d}.png')+"'");lines.append('duration '+str(ts[i+1]-t if i+1<len(ts) else .1))
 lines.append("file '"+str(data/'rgb'/f'{len(ts)-1:06d}.png')+"'");listing.write_text('\n'.join(lines)+'\n');dest=ROOT/'videos'/(name+'.mp4')
 if not dest.exists():
  temporary=dest.with_suffix('.encoding.mp4')
  subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','warning','-f','concat','-safe','0','-i',str(listing),'-vf','scale=640:360,fps=10','-c:v','libx264','-preset','veryfast','-crf','23','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],check=True)
  os.replace(temporary,dest)
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=width,height,codec_name','-of','json',str(dest)],text=True))
 assert abs(float(probe['format']['duration'])-(ts[-1]-ts[0]))<.5,'Unexpected video duration'
 (ROOT/'videos'/(name+'.verification.json')).write_text(json.dumps(probe,indent=2))
 print('Video ready',name,flush=True)
subprocess.run([sys.executable,str(TOOLS/'render_temporal_scene.py')],check=True)
(ROOT/'temporal-artifacts-ready.json').write_text(json.dumps(dict(sessions=3,index='temporal-index',map='temporal-map.html',videos='videos',server_deployed=False),indent=2))
