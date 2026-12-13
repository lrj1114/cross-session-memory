"""Existing local SuperPoint/LightGlue checkpoints plus dual-depth geometry gates."""
import os,sys,json,time
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
sys.path.insert(0,'/home/jialianzheng/daaam-ws/src/LightGlue')
import torch,numpy as np,cv2
from lightglue import SuperPoint,LightGlue
import verify_private_landmarks as v
torch.set_num_threads(4);extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();match=LightGlue(features='superpoint',mp=True).eval().cuda();features={};start=time.monotonic();result={'method':'local official SuperPoint + LightGlue; dual-depth PnP / rigid geometry gates','cross_date':[],'revisits':{},'attempted':{},'learned_matching':True,'manual_semantic_verified':False}
def feature(s,i):
 key=(s,i)
 if key not in features:
  rgb,dep=v.image(v.data[s][0],i);tensor=torch.from_numpy(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float().cuda()/255.;features[key]=extractor.extract(tensor,resize=640)
 return features[key]
with torch.inference_mode():
 for sa,sb in [(v.SESSIONS[0],v.SESSIONS[1]),(v.SESSIONS[0],v.SESSIONS[2])]+[(s,s) for s in v.SESSIONS]:
  ta=v.data[sa][4];tb=v.data[sb][4];tsa=v.data[sa][3];tsb=v.data[sb][3];candidates=set();step=30
  for ia in range(0,len(ta),step):
   ids=np.arange(0,len(tb),step);dist=np.linalg.norm(tb[ids,:3,3]-ta[ia,:3,3],axis=1);cos=tb[ids,:3,2]@ta[ia,:3,2];valid=(dist<9)&(cos>.45)
   if sa==sb:valid&=(np.abs(tsb[ids]-tsa[ia])>35)&(ids>ia)
   choices=ids[valid][np.argsort((dist+4*(1-cos))[valid])[:4]]
   for ib in choices:candidates.add((ia,int(ib)))
  accepted=[]
  for n,(ia,ib) in enumerate(sorted(candidates)):
   f0=feature(sa,ia);f1=feature(sb,ib);m=match({'image0':f0,'image1':f1})['matches'][0].cpu().numpy()
   if len(m)>=30:
    p=f0['keypoints'][0,m[:,0]].cpu().numpy();q=f1['keypoints'][0,m[:,1]].cpu().numpy();e=v.verify(sa,ia,sb,ib,(p,q))
    if e:e['learned_matches']=len(m);accepted.append(e)
   if n%40==0:print(sa,sb,n,'/',len(candidates),'verified',len(accepted),flush=True)
  result['attempted'][sa+'_'+sb]=len(candidates)
  if sa==sb:result['revisits'][sa]=accepted
  else:result['cross_date']+=accepted
  result['elapsed_s']=time.monotonic()-start;result['peak_cuda_allocated_mib']=torch.cuda.max_memory_allocated()/2**20;(v.OUT/'landmark-learned-checks.json').write_text(json.dumps(result,indent=2));features.clear();v.cache.clear();torch.cuda.empty_cache()
print('Done cross',len(result['cross_date']),'revisit',{k:len(x) for k,x in result['revisits'].items()},flush=True)
