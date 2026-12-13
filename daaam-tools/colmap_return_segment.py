"""Multi-view COLMAP reconstruction of return segments, scaled by RGB-D.

Uses known rectified intrinsics, cross-segment image matching and bundle
adjustment; no endpoint or old-pose prior in the image reconstruction.
"""
import argparse
import json
from pathlib import Path
import time
import sqlite3
import numpy as np
import pycolmap as pc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--database-source',type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=args.resume,parents=True)
    src=args.source
    n=len(json.loads((src/'timestamps.json').read_text()))
    indices=sorted(set(list(range(0,300,10))+list(range(n-1200,n,10))+[n-1]))
    names=[f'{i:06d}.png' for i in indices]
    camera=json.loads((src/'camera_info.json').read_text());K=np.array(camera['intrinsics'])
    db=args.output/'database.db';model_dir=args.output/'sparse';model_dir.mkdir(exist_ok=args.resume)
    reader=pc.ImageReaderOptions();reader.camera_model='PINHOLE'
    reader.camera_params=','.join(str(x) for x in [K[0,0],K[1,1],K[0,2],K[1,2]])
    extraction=pc.FeatureExtractionOptions();extraction.num_threads=8;extraction.use_gpu=False
    extraction.max_image_size=1280;extraction.sift.max_num_features=4096
    started=time.monotonic()
    saved_models=[f for f in model_dir.iterdir() if f.is_dir() and (f/'cameras.bin').exists()]
    if args.database_source and not db.exists():
        with sqlite3.connect(args.database_source) as original,sqlite3.connect(db) as compact:
            original.backup(compact)
            compact.execute('DELETE FROM matches');compact.execute('DELETE FROM two_view_geometries')
            for image_id,rows,cols,blob in compact.execute('SELECT image_id,rows,cols,data FROM keypoints').fetchall():
                keys=np.frombuffer(blob,np.float32).reshape(rows,cols)
                desc_row=compact.execute('SELECT rows,cols,data FROM descriptors WHERE image_id=?',(image_id,)).fetchone()
                descriptors=np.frombuffer(desc_row[2],np.uint8).reshape(desc_row[0],desc_row[1])
                # Preserve feature coverage across the image, not only a large
                # patch of repeated floor texture. Retain strong large-scale
                # features within each spatial bin.
                selection=[]
                for gy in range(6):
                    for gx in range(8):
                        group=np.where((keys[:,0]>=gx*camera['width']/8)&(keys[:,0]<(gx+1)*camera['width']/8)
                                       &(keys[:,1]>=gy*camera['height']/6)&(keys[:,1]<(gy+1)*camera['height']/6))[0]
                        if len(group):selection.extend(group[np.argsort(keys[group,2])[::-1]][:40])
                selection=np.array(sorted(selection),dtype=int)
                compact.execute('UPDATE keypoints SET rows=?,data=? WHERE image_id=?',
                                (len(selection),keys[selection].tobytes(),image_id))
                compact.execute('UPDATE descriptors SET rows=?,data=? WHERE image_id=?',
                                (len(selection),descriptors[selection].tobytes(),image_id))
            compact.commit()
        print('Reused features with spatially distributed cap of 1920/image',flush=True)
    if not (args.resume and saved_models) and not args.database_source:
        pc.extract_features(db,src/'rgb',image_names=names,camera_mode=pc.CameraMode.SINGLE,
                            reader_options=reader,extraction_options=extraction,device=pc.Device.cpu)
    matching=pc.FeatureMatchingOptions();matching.num_threads=8;matching.use_gpu=False
    matching.guided_matching=True
    if not (args.resume and saved_models):
        pairs=set()
        for i,a in enumerate(indices):
            for b in indices[i+1:i+11]:pairs.add((a,b))
        for a in indices:
            if a>=300:continue
            for b in indices:
                if b>=n-1200:pairs.add((a,b))
        pairfile=args.output/'pairs.txt'
        pairfile.write_text(''.join(f'{a:06d}.png {b:06d}.png\n' for a,b in sorted(pairs)))
        pairing=pc.ImportedPairingOptions();pairing.match_list_path=pairfile
        pc.match_image_pairs(db,matching_options=matching,pairing_options=pairing,device=pc.Device.cpu)
    options=pc.IncrementalPipelineOptions();options.num_threads=8;options.random_seed=0
    options.ba_refine_focal_length=False;options.ba_refine_principal_point=False;options.ba_refine_extra_params=False
    options.extract_colors=False;options.min_model_size=15;options.ba_global_max_num_iterations=100
    models=({int(f.name):pc.Reconstruction(f) for f in saved_models} if args.resume and saved_models
            else pc.incremental_mapping(db,src/'rgb',model_dir,options=options))
    summary=[];accepted=[]
    for model_id,model in models.items():
        images={int(Path(im.name).stem):im for im in model.images.values() if im.has_pose}
        first=[i for i in images if i<300];last=[i for i in images if i>=n-1200]
        summary.append(dict(model_id=model_id,registered=len(images),first_segment=len(first),last_segment=len(last),
                            first_index=min(images) if images else None,last_index=max(images) if images else None,
                            points=model.num_points3D()))
        if len(first)>=10 and len(last)>=30:accepted.append((len(images),model_id,model,images))
    (args.output/'models-summary.json').write_text(json.dumps(summary,indent=2))
    if not accepted:raise RuntimeError(f'No single reconstruction connects both return segments: {summary}')
    _,model_id,model,images=max(accepted,key=lambda item:item[0])
    ratios=[];per_image={}
    for index,im in images.items():
        depth=np.load(src/'depth'/f'{index:06d}.npy')
        transform=im.cam_from_world().matrix()
        values=[]
        for point in im.points2D:
            if not point.has_point3D():continue
            x,y=np.rint(point.xy).astype(int)
            if x<2 or y<2 or x>=depth.shape[1]-2 or y>=depth.shape[0]-2:continue
            patch=depth[y-1:y+2,x-1:x+2];valid=patch[(patch>.3)&(patch<8)]
            if len(valid)<5 or np.ptp(valid)>.15:continue
            z=(transform[:,:3]@model.points3D[point.point3D_id].xyz+transform[:,3])[2]
            if z<=0:continue
            values.append(float(np.median(valid))/float(z))
        if values:
            per_image[str(index)]=dict(points=len(values),median_scale=float(np.median(values)))
            # Limit correlation from hundreds of points in one image.
            ratios.extend(values[::max(1,len(values)//50)])
    if len(ratios)<200:raise RuntimeError('Too few RGB-D scale observations')
    ratios=np.array(ratios);scale=float(np.median(ratios))
    relative_mad=float(np.median(abs(ratios-scale))/scale)
    if relative_mad>.2:raise RuntimeError(f'Unstable RGB-D scale: relative MAD={relative_mad}')
    first=sorted(i for i in images if i<300)
    last=sorted(i for i in images if i>=n-1200)
    first=first[:8];last=last[-8:]
    edges=[]
    for a in first:
        for b in last:
            # Multi-view bundle-adjusted transforms; metric scale only affects translation.
            A=np.eye(4);A[:3]=images[a].cam_from_world().matrix()
            B=np.eye(4);B[:3]=images[b].cam_from_world().matrix()
            T=B@np.linalg.inv(A);T[:3,3]*=scale
            if min(images[a].num_points3D,images[b].num_points3D)<40:continue
            edges.append(dict(a=a*3,b=b*3,T_b_a=T.tolist(),
                              inliers=min(images[a].num_points3D,images[b].num_points3D),
                              median_3d_error_m=None,requires_temporal_consistency=True,
                              visual_separation_m=float(np.linalg.norm(T[:3,3])),
                              verification='Shared COLMAP reconstruction and multi-view bundle adjustment; metric RGB-D scale'))
    if not edges:raise RuntimeError('No return constraints with sufficient reconstructed observations')
    report=dict(method='COLMAP 4.2.1 calibrated multi-view SfM + RGB-D median scale',
                model_id=model_id,models=summary,scale=scale,relative_scale_mad=relative_mad,
                scale_observations=len(ratios),per_image_scale=per_image,edges=edges,
                uses_endpoint_identity_prior=False,elapsed_s=time.monotonic()-started)
    learned=args.output/'learned-matching.json'
    if learned.exists():report['learned_matching']=json.loads(learned.read_text())
    (args.output/'loops.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('edges','per_image_scale')},indent=2),flush=True)


if __name__=='__main__':main()
