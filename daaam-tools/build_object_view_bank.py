"""Reconstruct auditable RGB-D object views using saved oriented 3D boxes.
These depth-consistent masks are new geometric proposals, NOT original tracker masks.
"""
import argparse,json,time,yaml
from pathlib import Path
from collections import OrderedDict
import numpy as np,cv2,spark_dsg as sd
from PIL import Image
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')

def description(a):
 t=str(a.metadata.get().get('description') or a.name or '').strip()
 return '' if t.lower() in ('','unknown') or t.startswith('label_') else t

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--session',action='append');p.add_argument('--max-objects',type=int,default=0);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=[];coverage=[]
 for session in a.session or ['20260827_151638','20260911_151539','20260914_111154']:
  dest=a.output/session;dest.mkdir(exist_ok=True);data=R/'datasets'/session;g=sd.DynamicSceneGraph.load(str(R/'semantics'/session/'clustered_dsg_with_summaries.json'));K=np.array(json.loads((data/'camera_info.json').read_text())['intrinsics']);poses=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((data/'timestamps.json').read_text()));H,W=np.load(data/'depth/000000.npy').shape
  corr=yaml.load((R/'maps'/session/'corrections.yaml').read_text(),Loader=yaml.CSafeLoader);hist={int(x['label']):x.get('temporal_history',{}) for x in corr['label_names']};cache=OrderedDict();count=0
  for n in g.get_layer('OBJECTS').nodes:
   if a.max_objects and count>=a.max_objects:break
   count+=1;attrs=n.attributes;bb=attrs.bounding_box;key=session+':'+str(n.id);rec=dict(id=key,session_id=session,source_node_id=str(n.id),semantic_id=int(attrs.semantic_label),description=description(attrs),position_m=np.asarray(attrs.position).tolist(),status='no_valid_view',mask_provenance='depth points inside saved oriented 3D box, not original tracking mask',dimensions_m=np.asarray(bb.dimensions).tolist(),dynamic_identity_verified=False)
   if not bb.is_valid() or np.any(np.asarray(bb.dimensions)<=0) or max(bb.dimensions)>12:
    rec['reason']='invalid_or_large_box';rows.append(rec);continue
   center=np.asarray(bb.world_P_center);rotation=np.asarray(bb.world_R_center);dims=np.asarray(bb.dimensions);rec.update(box_center_m=center.tolist(),box_rotation=rotation.tolist())
   times=np.array(hist.get(rec['semantic_id'],{}).get('timestamps',[]));indices=np.searchsorted(ts,times);indices=np.clip(indices,0,len(ts)-1)
   if not len(indices):
    for start,end in zip(attrs.first_observed_ns,attrs.last_observed_ns):
     if ts[0]-.2<=int(start)/1e9<=int(end)/1e9<=ts[-1]+.2:indices=np.r_[indices,np.linspace(np.searchsorted(ts,int(start)/1e9),min(len(ts)-1,np.searchsorted(ts,int(end)/1e9)),24,dtype=int)]
   if not len(indices):indices=np.arange(0,len(ts),10)
   indices=np.unique(indices.astype(int));delta=center-poses[indices,:3,3];cp=np.einsum('nji,nj->ni',poses[indices,:3,:3],delta);u=K[0,0]*cp[:,0]/np.maximum(cp[:,2],1e-6)+K[0,2];v=K[1,1]*cp[:,1]/np.maximum(cp[:,2],1e-6)+K[1,2];valid=(cp[:,2]>.3)&(cp[:,2]<8)&(u>0)&(u<W)&(v>0)&(v<H)
   candidates=indices[valid];quality=cp[valid,2]*(1+((u[valid]-W/2)/W)**2+((v[valid]-H/2)/H)**2);candidates=candidates[np.argsort(quality)];candidates=candidates[::max(1,len(candidates)//60)][:12]
   best=None
   corners=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*dims/2@rotation.T+center
   for index in candidates:
    index=int(index);T=poses[index];C=(corners-T[:3,3])@T[:3,:3]
    if np.min(C[:,2])<=.05:continue
    uv=C[:,:2]/C[:,2,None]@K[:2,:2].T+K[:2,2];x0,y0=np.maximum(0,np.floor(uv.min(0)-3).astype(int));x1,y1=np.minimum([W,H],np.ceil(uv.max(0)+4).astype(int))
    if x1-x0<8 or y1-y0<8:continue
    if index not in cache:
     cache[index]=np.load(data/'depth'/f'{index:06d}.npy')
     if len(cache)>48:cache.popitem(last=False)
    depth=cache[index][y0:y1,x0:x1];vv,uu=np.mgrid[y0:y1,x0:x1];points=np.stack(((uu-K[0,2])*depth/K[0,0],(vv-K[1,2])*depth/K[1,1],depth),axis=-1);local=(points@T[:3,:3].T+T[:3,3]-center)@rotation;mask=(np.abs(local)<=dims/2+.04).all(2)&(depth>.25)&(depth<8)
    N,L,S,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    if N<=1:continue
    component=1+int(np.argmax(S[1:,cv2.CC_STAT_AREA]));mask=L==component;area=int(mask.sum())
    if area<100:continue
    # Prefer well-supported visible surface area; penalize near-clipped boxes.
    score=area*(.7 if x0==0 or y0==0 or x1==W or y1==H else 1)
    if best is None or score>best[0]:best=(score,index,(x0,y0,x1,y1),mask,area)
   if best:
    _,index,(x0,y0,x1,y1),mask,area=best;rgb=np.array(Image.open(data/'rgb'/f'{index:06d}.png').convert('RGB'));full=np.zeros((H,W),dtype='uint8');full[y0:y1,x0:x1]=mask*255;stem=str(n.id).replace('(','_').replace(')','');maskpath=dest/(stem+'-mask.png');croppath=dest/(stem+'-crop.jpg');Image.fromarray(full).save(maskpath)
    yy,xx=np.where(full);box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)];crop=rgb[box[1]:box[3],box[0]:box[2]].copy();cm=full[box[1]:box[3],box[0]:box[2]]>0;crop[~cm]=128;Image.fromarray(crop).save(croppath,quality=94)
    rec.update(status='view_ready',frame_index=index,timestamp_unix_s=float(ts[index]),relative_s=float(ts[index]-ts[0]),source_rgb=str(data/'rgb'/f'{index:06d}.png'),mask_path=str(maskpath),crop_path=str(croppath),pixel_bbox=box,mask_pixels=area,mask_validated_by_human=False)
   else:rec['reason']='no_depth_supported_visible_component'
   rows.append(rec)
   if count%100==0:print(session,count,'ready',sum(x['status']=='view_ready' for x in rows if x['session_id']==session),flush=True)
  subset=[x for x in rows if x['session_id']==session];coverage.append(dict(session=session,objects=len(subset),view_ready=sum(x['status']=='view_ready' for x in subset),missing_descriptions=sum(not x['description'] for x in subset),missing_with_view=sum(not x['description'] and x['status']=='view_ready' for x in subset)))
  (a.output/'records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 report=dict(sessions=coverage,elapsed_s=time.monotonic()-started,method='RGB-D visibility + oriented saved 3D box membership + largest connected component',limits=['Reconstructed masks may include wrong pixels when geometry is wrong','No claim to recover original segmentation masks','Regular OBJECTS only, no unsupported background positions'])
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
