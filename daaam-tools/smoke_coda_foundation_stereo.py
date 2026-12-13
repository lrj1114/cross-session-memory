"""Finite real-CODa depth smoke run. Does not claim benchmark QA results."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path('/home/jialianzheng/daaam-runtime/navqa-table1-20261103')
SOURCE=ROOT/'sources/FoundationStereo'
STATUS=ROOT/'status.json'

def status(stage, **kw):
    data=dict(stage=stage,updated_unix=time.time(),benchmark='Original NaVQA / Table 1',questions_scored=0,**kw)
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(STATUS)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',type=int,default=3)
    parser.add_argument('--wait-for-download',action='store_true')
    args=parser.parse_args()
    if args.frames<1:raise ValueError('frames must be positive')
    OUT=ROOT/('depth-smoke' if args.frames==3 else 'depth-seq0');OUT.mkdir(exist_ok=True)
    if args.wait_for_download:
        status('waiting_for_seq0_download',queued_frames=args.frames,note='Full-sequence depth preprocessing is queued; scene graph and QA evaluation are not running.')
        deadline=time.monotonic()+12*3600
        while True:
            state=json.loads((ROOT/'data/CODa/download-0.json').read_text())
            if state['stage']=='complete':break
            if state['stage']=='failed':raise RuntimeError('Input download failed: '+state.get('error',''))
            if time.monotonic()>deadline:raise TimeoutError('Input download not complete within 12 hours')
            time.sleep(10)
    weights=ROOT/'models/FoundationStereo/11-33-40/model_best_bp2.pth'
    deadline=time.monotonic()+3600
    status('waiting_for_stereo_weights',note='Only finite depth preprocessing is queued; graph and QA evaluation are not running.')
    while not weights.exists():
        if time.monotonic()>deadline:raise TimeoutError('Stereo checkpoint not ready after one hour')
        time.sleep(5)
    sys.path[:0]=[str(ROOT/'env-overlay'),str(SOURCE)]
    os.environ['FOUNDATION_STEREO_LOCAL_DINO']=str(SOURCE/'dinov2')
    os.environ['XFORMERS_DISABLED']='1'
    import cv2
    import numpy as np
    import torch
    import yaml
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder
    from Utils import set_seed
    torch.set_num_threads(4);set_seed(0)
    started=time.monotonic()
    status('loading_stereo_model',gpu_physical=os.environ.get('CUDA_VISIBLE_DEVICES','unset'))
    cfg=OmegaConf.load(weights.parent/'cfg.yaml')
    cfg.valid_iters=32
    model=FoundationStereo(cfg)
    checkpoint=torch.load(weights,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'],strict=True)
    del checkpoint
    model=model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    coda=ROOT/'data/CODa'
    intr=yaml.safe_load((coda/'calibrations/0/calib_cam0_intrinsics.yaml').read_text())
    extr=yaml.safe_load((coda/'calibrations/0/calib_cam0_to_cam1.yaml').read_text())
    scale=float(os.environ.get('STEREO_SMOKE_SCALE','0.5'))
    fx=float(intr['projection_matrix']['data'][0])*scale;baseline=float(np.linalg.norm(extr['extrinsic_matrix']['T']))
    result=dict(stage='complete',purpose=('Stereo input smoke' if args.frames==3 else 'Full seq0 depth preprocessing')+' only; no scene graph / QA score',
                model='FoundationStereo official 11-33-40 ViT-small',iterations=32,
                source_revision='132a18ef5af47a27ae99f7f639f7cad3c979eb9b',
                full_checkpoint_strict_load=True,fx_pixels=fx,baseline_m=baseline,
                inference_mode='direct at half resolution; preliminary 4090 adaptation, not paper-matched depth configuration',
                image_scale=scale,
                calibration_accuracy_validated=False,gpu_name=torch.cuda.get_device_name(),frames=[])
    if args.frames>len(np.loadtxt(coda/'timestamps/0.txt')):raise ValueError('Requested more frames than sequence contains')
    for index in range(args.frames):
        status('depth_smoke' if args.frames==3 else 'seq0_depth_preprocessing',completed=index,total=args.frames)
        imgs=[cv2.cvtColor(cv2.imread(str(coda/f'2d_rect/{cam}/0/2d_rect_{cam}_0_{index}.png')),cv2.COLOR_BGR2RGB) for cam in ('cam0','cam1')]
        imgs=[cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) for img in imgs]
        tensors=[torch.as_tensor(img).cuda().float()[None].permute(0,3,1,2) for img in imgs]
        padder=InputPadder(tensors[0].shape,divis_by=32,force_square=False)
        a,b=padder.pad(*tensors)
        torch.cuda.synchronize();t0=time.monotonic()
        with torch.inference_mode(),torch.amp.autocast('cuda'):
            if a.shape[2]>1000 or a.shape[3]>1000:
                disparity=model.run_hierachical(a,b,iters=32,test_mode=True,small_ratio=0.5)
            else:
                disparity=model.forward(a,b,iters=32,test_mode=True)
        torch.cuda.synchronize();elapsed=time.monotonic()-t0
        disparity=padder.unpad(disparity.float()).cpu().numpy().reshape(imgs[0].shape[:2])
        valid=np.isfinite(disparity)&(disparity>0)
        depth=np.zeros_like(disparity);depth[valid]=fx*baseline/disparity[valid]
        np.save(OUT/f'depth-{index}.npy',depth)
        finite=np.isfinite(depth)&(depth>0)&(depth<65.535)
        cv2.imwrite(str(OUT/f'depth-{index}-mm.png'),np.where(finite,depth*1000,0).astype(np.uint16))
        result['frames'].append(dict(index=index,resolution=list(depth.shape),inference_seconds=elapsed,
                                     valid_fraction=float(valid.mean()),mapping_depth_005_to_20m_fraction=float((valid&(depth>=0.05)&(depth<=20)).mean()),depth_m_percentiles=np.percentile(depth[valid],[5,50,95]).tolist()))
        if index%100==0:
            (OUT/'progress.json').write_text(json.dumps(dict(completed=index+1,total=args.frames,elapsed_seconds=time.monotonic()-started),indent=2))
    result.update(elapsed_seconds=time.monotonic()-started,
                  torch_peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                  torch_peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                  note='These are raw stereo model predictions; depth/pose calibration still requires independent validation.')
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    status('depth_smoke_complete' if args.frames==3 else 'seq0_depth_complete',result=str(OUT/'result.json'),next_step='Full mapping and original-protocol QA remain pending; no benchmark score yet.')
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('depth_smoke_failed',error=repr(exc));traceback.print_exc();sys.exit(1)
