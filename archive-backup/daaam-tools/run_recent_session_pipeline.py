"""Wait for verified transfers, export RGB-D, validate cross-sensor poses, and map one session."""
import argparse,json,subprocess,os,time,sys
from pathlib import Path
import psutil,yaml
p=argparse.ArgumentParser();p.add_argument('--session',required=True);p.add_argument('--gpus',required=True);args=p.parse_args();name=args.session;gpus=args.gpus.split(',')
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');OLD=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030');TOOLS=Path('/home/jialianzheng/daaam-tools');SRC=Path('/home/jialianzheng/demo-l3')/name
state=ROOT/('pipeline-'+name+'.json')
def status(stage,**extra):state.write_text(json.dumps(dict(session=name,stage=stage,updated_unix_s=time.time(),**extra),indent=2));print(name,stage,extra,flush=True)
def run(script,argv):subprocess.run([sys.executable,'-u',str(TOOLS/script),*map(str,argv)],check=True)
try:
 status('waiting_for_verified_camera_transfer')
 while not (SRC/'realsense.bag.verification.json').exists():time.sleep(5)
 status('export_rgbd');raw=ROOT/'rgbd'/name
 if not (raw/'export-report.json').exists():run('export_realsense_rgbd.py',['--bag',SRC/'realsense.bag','--output',raw])
 status('validate_camera_body_geometry');run('validate_camera_lidar_geometry.py',['--session',name,'--data',raw]);validation=json.loads((ROOT/'calibration'/('depth-lidar-validation-'+name+'.json')).read_text());metric=validation['summary']['estimated_extrinsic']
 if metric['median_of_frame_medians_m']>.35:raise RuntimeError('Transferred extrinsics fail geometry check; recalibration required')
 data=ROOT/'datasets'/name;status('prepare_body_camera_poses',geometry=metric)
 if not (data/'manifest.json').exists():run('prepare_lidar_camera_dataset.py',['--session',name,'--base',raw,'--output',data])
 cfg=yaml.safe_load((OLD/'pipeline-realtime-candidate.yaml').read_text());cfg['segmentation']['device']='cuda:0';cfg['tracking']['device']='cuda:0';cfg['grounding']['cuda_device']=gpus[1];cfg['grounding']['cuda_devices']=gpus[1:];cfg['segmentation']['min_mask_region_area']=75;cfg['workers']['assignment_config']['min_mask_region_area']=75;path=ROOT/('pipeline-'+name+'.yaml');path.write_text(yaml.safe_dump(cfg))
 if gpus[0]=='0':
  status('waiting_for_first_mapping_gpu')
  original=json.loads((ROOT/'map-jobs.json').read_text())[0]['pid']
  while psutil.pid_exists(original):
   if psutil.Process(original).status()==psutil.STATUS_ZOMBIE:break
   time.sleep(5)
 output=ROOT/'maps'/name;status('mapping',physical_gpus=gpus)
 command=['bash','-c','source /home/jialianzheng/daaam-runtime/activate.sh\nexec python -u /home/jialianzheng/daaam-tools/run_realsense_daaam.py --dataset '+str(data)+' --output '+str(output)+' --max-frames 1000000 --scale 1 --parallel-hydra --overlap-hydra --prefetch --pipeline-config '+str(path)+' --hydra-config '+str(ROOT/'hydra-grounded.yaml')+' --drain-timeout 120']
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=args.gpus
 proc=subprocess.Popen(command,env=env);status('mapping',pid=proc.pid,physical_gpus=gpus,command=command)
 mon=subprocess.Popen([sys.executable,str(TOOLS/'monitor_mapping_job.py'),'--pid',str(proc.pid),'--output',str(output)],stdout=(ROOT/'logs'/('gpu-'+name+'.log')).open('ab'),stderr=subprocess.STDOUT)
 if proc.wait()!=0:raise RuntimeError('DAAAM failed; see pipeline log')
 mon.wait(timeout=20);status('export_map');run('audit_map.py',[output]);run('view_map_html.py',[output,'--poses',data/'pose/poses.txt','--title','DAAAM '+name+' camera poses from LiDAR + measured ground reference'])
 status('complete',report=str(output/'end-to-end-report.json'),data=str(data))
except Exception as e:
 status('failed',error=str(e));raise
