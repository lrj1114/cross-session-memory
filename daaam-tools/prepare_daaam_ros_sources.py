"""Create pinned pristine source checkouts; ROS wrapper downloads are bounded source-only clones."""
from pathlib import Path
import subprocess,json
r=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104');ws=r/'ros-ws/src';ws.mkdir(parents=True,exist_ok=True)
local={'daaam':r/'sources/DAAAM','daaam_ros':r/'sources/DAAAM-ROS','hydra':r/'sources/Hydra','spark_dsg':r/'sources/spark_dsg','khronos':r/'sources/Khronos'}
for name in ['config_utilities','kimera_pgmo','kimera_rpgo','pose_graph_tools','spatial_hash','teaser_plusplus','small_gicp']:local[name]=Path('/home/jialianzheng/daaam-ws/src')/name
for name,source in local.items():
 dest=ws/name
 if not dest.exists():subprocess.run(['git','-C',str(source),'worktree','add','--detach',str(dest),'HEAD'],check=True)
for name,repo,branch in [('hydra_ros','Hydra-ROS','project/daaam'),('ianvs','Ianvs','main'),('semantic_inference','semantic_inference','main')]:
 dest=ws/name
 if not dest.exists():subprocess.run(['git','clone','--depth','1','--branch',branch,'https://github.com/MIT-SPARK/'+repo+'.git',str(dest)],check=True)
 print('source ready',name,flush=True)
manifest={}
for path in ws.iterdir():
 if (path/'.git').exists():manifest[path.name]={'commit':subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD']).decode().strip(),'tracked_status':subprocess.check_output(['git','-C',str(path),'status','--porcelain','--untracked-files=no']).decode()}
(r/'ros-source-manifest.json').write_text(json.dumps(manifest,indent=2))
