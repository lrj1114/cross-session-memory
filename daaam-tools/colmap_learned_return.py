"""COLMAP multi-view return reconstruction using official learned matches."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import numpy as np
import torch
import pycolmap as pc
from lightglue import SuperPoint,LightGlue
from lightglue.utils import load_image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--database-source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(exist_ok=False,parents=True)
    database=args.output/'database.db'
    with sqlite3.connect(args.database_source) as old,sqlite3.connect(database) as new:
        old.backup(new)
        records=new.execute('SELECT image_id,name FROM images').fetchall()
        for table in ('matches','two_view_geometries','keypoints','descriptors'):new.execute('DELETE FROM '+table)
        new.commit()
    lookup={int(Path(name).stem):(image_id,name) for image_id,name in records}
    indices=sorted(lookup)
    count=len(json.loads((args.source/'timestamps.json').read_text()))
    torch.set_num_threads(4)
    extractor=SuperPoint(max_num_keypoints=2048).eval().cuda(0)
    matcher=LightGlue(features='superpoint',mp=True).eval().cuda(0)
    features={};db=pc.Database.open(database)
    with torch.inference_mode():
        for index in indices:
            f=extractor.extract(load_image(args.source/'rgb'/lookup[index][1]).cuda(0),resize=1280)
            features[index]=f
            db.write_keypoints(lookup[index][0],f['keypoints'][0].cpu().numpy().astype(np.float32)+.5)
        pairs=set()
        for i,a in enumerate(indices):
            for b in indices[i+1:i+11]:pairs.add((a,b))
        for a in indices:
            if a>=300:continue
            for b in indices:
                if b>=count-660:pairs.add((a,b))
        written=[]
        for i,(a,b) in enumerate(sorted(pairs)):
            matches=matcher({'image0':features[a],'image1':features[b]})['matches'][0].cpu().numpy().astype(np.uint32)
            if len(matches)>=15:
                db.write_matches(lookup[a][0],lookup[b][0],matches)
                written.append(f'{lookup[a][1]} {lookup[b][1]}\n')
            if i%100==0:print('Learned pairs',i,'/',len(pairs),'saved',len(written),flush=True)
    db.close()
    pairfile=args.output/'pairs.txt';pairfile.write_text(''.join(written))
    del features,extractor,matcher
    torch.cuda.empty_cache()
    print('Geometric verification',flush=True)
    pc.verify_matches(database,pairfile)
    modeldir=args.output/'sparse';modeldir.mkdir()
    options=pc.IncrementalPipelineOptions();options.num_threads=8;options.random_seed=0
    options.ba_refine_focal_length=False;options.ba_refine_principal_point=False;options.ba_refine_extra_params=False
    options.min_model_size=15;options.extract_colors=False
    pc.incremental_mapping(database,args.source/'rgb',modeldir,options=options)
    (args.output/'learned-matching.json').write_text(json.dumps(dict(
        method='Official SuperPoint + LightGlue followed by COLMAP geometric verification and bundle adjustment',
        pairs_requested=len(pairs),pairs_with_matches=len(written),uses_endpoint_identity_prior=False),indent=2))
    # Reuse metric scale and loop-export validation from the calibrated SfM tool.
    sys.argv=['colmap_return_segment.py','--source',str(args.source),'--output',str(args.output),'--resume']
    from colmap_return_segment import main as export
    export()


if __name__=='__main__':main()
