import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from daaam.utils.embedding import CLIPHandler
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text());dest=a.root/'features';dest.mkdir(exist_ok=True)
clip=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device='cuda:0')
for sid in sorted(m['sessions'])[a.shard::a.shards]:
 out=dest/(sid+'.npz')
 if out.exists():continue
 d=Path(m['sessions'][sid]['dataset']);ts=json.loads((d/'timestamps.json').read_text());ix=np.unique(np.r_[np.arange(0,len(ts),20 if sid==m['reference'] else 40),len(ts)-1]);fs=[]
 for start in range(0,len(ix),32):
  images=[]
  for i in ix[start:start+32]:
   with Image.open(d/'rgb'/f'{i:06d}.png') as im:images.append(im.convert('RGB'))
  fs.append(clip.extract_image_features(images,batch_size=32))
 np.savez_compressed(out,frames=ix,features=np.concatenate(fs),dataset=str(d));print(sid,len(ix),flush=True)
