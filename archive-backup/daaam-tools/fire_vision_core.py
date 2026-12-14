"""Geometry, duplicate suppression and causal tracking for real RGB-D detections."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(0,hi-lo).prod();area=lambda v:max(0,v[2]-v[0])*max(0,v[3]-v[1]);return float(inter/max(1e-9,area(a)+area(b)-inter))
def nms(detections,threshold=.45,class_agnostic=False):
 kept=[]
 for d in sorted(detections,key=lambda d:-d['score']):
  if all((not class_agnostic and d['concept']!=k['concept']) or iou(d['box'],k['box'])<threshold for k in kept):kept.append(d)
 return kept

def locate(box,depth,K,pose):
 h,w=depth.shape;x0,y0,x1,y1=box;cx=(x0+x1)/2;cy=(y0+y1)/2;bw=x1-x0;bh=y1-y0
 # Use the central body, not an unsegmented box edge that may sample the wall.
 xa=max(0,int(cx-.22*bw));xb=min(w,int(cx+.22*bw)+1);ya=max(0,int(cy-.2*bh));yb=min(h,int(cy+.25*bh)+1)
 patch=depth[ya:yb,xa:xb];good=patch[(patch>.25)&(patch<12)&np.isfinite(patch)]
 if len(good)<4:return dict(position_m=None,depth_valid_fraction=0.,depth_spread_m=None)
 z=float(np.median(good));spread=float(np.quantile(good,.8)-np.quantile(good,.2));p=np.array([(cx-K[0,2])*z/K[0,0],(cy-K[1,2])*z/K[1,1],z]);world=pose[:3,:3]@p+pose[:3,3]
 return dict(position_m=world.tolist(),depth_m=z,depth_valid_fraction=float(len(good)/max(1,patch.size)),depth_spread_m=spread,geometry_supported=spread<.5 and len(good)/max(1,patch.size)>.4)

def project(point,K,pose):
 p=(np.asarray(point)-pose[:3,3])@pose[:3,:3]
 if p[2]<=.15:return None
 return np.array([K[0,0]*p[0]/p[2]+K[0,2],K[1,1]*p[1]/p[2]+K[1,2],p[2]])

class Tracker:
 """Per-visit assignment. Simultaneous detections always remain separate tracks."""
 def __init__(self):self.tracks=[];self.next_id=0
 def update(self,frame_index,detections,K,pose,image_size):
  h,w=image_size;active=[t for t in self.tracks if frame_index-t['last_frame']<=100];cost=np.full((len(active),len(detections)),1e6)
  for i,t in enumerate(active):
   for j,d in enumerate(detections):
    if t['concept']!=d['concept'] and not (t['concept'].startswith('fire_') and d['concept'].startswith('fire_')):continue
    overlap=iou(t['last_box'],d['box']);world=t.get('position_m');pos=d.get('position_m');dist=np.linalg.norm(np.asarray(world)-pos) if world is not None and pos is not None else None
    uv=project(world,K,pose) if world is not None else None;center=(np.array(d['box'][:2])+d['box'][2:])/2;scale=max(8,d['box'][3]-d['box'][1]);pixel=np.linalg.norm(center-uv[:2])/scale if uv is not None else 99
    # Bounded metric+reprojection association; IOU only across nearby frames.
    if dist is not None and dist<.65 and pixel<1.2:cost[i,j]=dist+.2*pixel
    elif frame_index-t['last_frame']<=12 and overlap>.3:cost[i,j]=1-overlap+.4
  matched={}
  if len(active) and len(detections):
   a,b=linear_sum_assignment(cost)
   for i,j in zip(a,b):
    if cost[i,j]<1.5:matched[int(j)]=active[int(i)]
  output=[]
  for j,d in enumerate(detections):
   t=matched.get(j)
   if t is None:
    t=dict(track_id=self.next_id,concept=d['concept'],first_frame=frame_index,last_frame=frame_index,last_box=d['box'],position_m=d.get('position_m'),observations=[],positions=[]);self.next_id+=1;self.tracks.append(t)
   t['last_frame']=frame_index;t['last_box']=d['box']
   if d.get('position_m') is not None and d.get('geometry_supported'):
    t['positions'].append(d['position_m']);t['position_m']=np.median(t['positions'][-20:],axis=0).tolist()
   t['observations'].append(dict(frame_index=frame_index,score=d['score'],box=d['box'],position_m=d.get('position_m')));output.append(dict(d,track_id=t['track_id']))
  return output

def coverage(anchors,detections,K,pose,depth,concept):
 """Expected-location visibility gate. No detection is not automatically a disappearance."""
 h,w=depth.shape;checks=[]
 for anchor in anchors:
  uv=project(anchor,K,pose)
  if uv is None:checks.append(dict(visible=False,reason='behind_camera'));continue
  u,v,z=uv;safe=10<=u<w-10 and 10<=v<h-10 and .3<z<9
  if not safe:checks.append(dict(visible=False,reason='out_of_safe_view'));continue
  yi,xi=int(v),int(u);patch=depth[max(0,yi-2):yi+3,max(0,xi-2):xi+3];valid=patch[(patch>.25)&(patch<12)&np.isfinite(patch)]
  if len(valid)<4:checks.append(dict(visible=False,reason='no_depth'));continue
  surface=float(np.median(valid));occluded=surface<z-.45
  checks.append(dict(visible=not occluded,reason='foreground_occluder' if occluded else 'depth_visible',pixel=[float(u),float(v)],anchor_depth_m=float(z),surface_depth_m=surface))
 return dict(complete_view=bool(checks) and all(c['visible'] for c in checks),checks=checks,assumption='Estimated poses/depth and anchor centers; geometric visibility proposal, not human ground truth')

def compare_visits(baseline,current):
 """A previously observed count is an empirical baseline, not learned permanent normality."""
 result=dict(baseline_visit=baseline.get('visit'),current_visit=current.get('visit'),baseline_count=baseline.get('count'),current_count=current.get('count'),status='uncertain',basis='earliest qualified visit, not permanent semantic normality')
 if baseline.get('first_observed_at',0)>current.get('first_observed_at',float('inf')):result['reason']='future visit cannot serve as past baseline';return result
 if not baseline.get('qualified') or not current.get('qualified'):result['reason']='insufficient repeated count/visibility/alignment evidence';return result
 a=baseline['count'];b=current['count'];result['status']='same_count' if a==b else 'count_decrease_candidate' if b<a else 'count_increase_candidate';result['reason']='automatic detector comparison; requires accuracy and missing-case validation';return result

def non_equipment_veto(checks):
 """Do not turn one weak crop disagreement into a missing-object count."""
 return len(checks)>=2 and all(e['top_class'] in ['traffic_bollard','trash_bin'] and e['margin']>.002 for e in checks)
