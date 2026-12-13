"""General multi-date SE(3) graph with endpoint-based regional holdouts.

All incident cross-date constraints near a held-out location are removed,
including bridge edges. Within-date odometry remains. No endpoint/floor prior.
"""
import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam


def reachable_transforms(reference, edges, poses):
    transforms={reference:np.eye(4)}
    while True:
        changed=False
        for e in edges:
            a,b=e['a'],e['b']; A=poses[a][e['i']]; B=poses[b][e['j']]; T=np.array(e['T'])
            if a in transforms and b not in transforms:
                transforms[b]=transforms[a]@A@np.linalg.inv(T)@np.linalg.inv(B);changed=True
            elif b in transforms and a not in transforms:
                transforms[a]=transforms[b]@B@T@np.linalg.inv(A);changed=True
        if not changed:return transforms


def blocked_edge(e, held_positions, poses, buffer=10.):
    return any(s in held_positions and len(held_positions[s]) and
               np.min(np.linalg.norm(held_positions[s]-poses[s][i,:3,3],axis=1))<buffer
               for s,i in [(e['a'],e['i']),(e['b'],e['j'])])


def interpolate_geometry(source, timestamps, indices, optimized, measured=None):
    """Use measured within-segment geometry, not the superseded visual shape."""
    C=optimized@np.linalg.inv(source[indices]);allC=np.repeat(np.eye(4)[None],len(source),axis=0)
    allC[:,:3,:3]=Slerp(timestamps[indices],Rotation.from_matrix(C[:,:3,:3]))(timestamps).as_matrix()
    allC[:,:3,3]=np.column_stack([np.interp(timestamps,timestamps[indices],C[:,j,3]) for j in range(3)])
    result=allC@source
    if measured is not None:
        P,valid=measured
        for k,(i,j) in enumerate(zip(indices[:-1],indices[1:])):
            if not valid[i:j+1].all():continue
            ends=optimized[k:k+2]@np.linalg.inv(P[[i,j]])
            cc=np.repeat(np.eye(4)[None],j-i+1,axis=0)
            cc[:,:3,:3]=Slerp(timestamps[[i,j]],Rotation.from_matrix(ends[:,:3,:3]))(timestamps[i:j+1]).as_matrix()
            cc[:,:3,3]=np.column_stack([np.interp(timestamps[i:j+1],timestamps[[i,j]],ends[:,v,3]) for v in range(3)])
            result[i:j+1]=cc@P[i:j+1]
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--no-local',action='store_true');p.add_argument('--output-name',default='joint');p.add_argument('--odometry-root',type=Path);p.add_argument('--fit-only',action='store_true');p.add_argument('--robust-odometry',action='store_true');p.add_argument('--cross-sigma',type=float,default=.1);p.add_argument('--cross-rotation-sigma',type=float,default=.02);p.add_argument('--cross-huber',type=float,default=1.345,help='0 for quadratic diagnostic; larger values test robust-loss suppression');p.add_argument('--odometry-rotation-sigma',type=float,default=.01);p.add_argument('--odometry-translation-sigma',type=float,default=.04);a=p.parse_args();root=a.root
    manifest=json.loads((root/'input-manifest.json').read_text());ref=manifest['reference'];poses={};times={};edges=[];inputs=[]
    for sid,s in manifest['sessions'].items():
        d=Path(s['dataset']);raw=(d/'pose/poses.txt').read_bytes()
        if s.get('pose_sha256'):assert hashlib.sha256(raw).hexdigest()==s['pose_sha256']
        poses[sid]=np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4);times[sid]=np.array(json.loads((d/'timestamps.json').read_text()))
    files=[(ref,root/(s+'.json')) for s in poses if s!=ref]
    for folder in sorted((root/'bridges').glob('*')):
        if not folder.is_dir():continue
        bm=json.loads((folder/'input-manifest.json').read_text())
        for path in sorted(folder.glob('*-temporal-support.json')):files.append((bm['reference'],path))
    for reference,path in files:
        d=json.loads(path.read_text());sid=d['session_id'] if 'session_id' in d else path.stem;best={}
        for e in d['anchors']:
            j=e['target_frame']
            if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
        for e in best.values():edges.append({'a':reference,'b':sid,'i':e['reference_frame'],'j':e['target_frame'],'T':e['T_b_a'],'inliers':e['inliers'],'source':str(path)})
        inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'edges':len(best)})
    # Deduplicate physical image pairs if reciprocal discovery supplied them twice.
    unique={}
    for e in edges:
        key=tuple(sorted([(e['a'],e['i']),(e['b'],e['j'])]))
        if key not in unique or e['inliers']>unique[key]['inliers']:unique[key]=e
    edges=list(unique.values()); intra=[]
    for path in sorted((root/'intra').glob('*-temporal-support.json')):
        d=json.loads(path.read_text());sid=d['session_id'];best={}
        for e in d['anchors']:
            j=e['target_frame']
            if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
        for e in best.values():intra.append({'a':sid,'b':sid,'i':e['reference_frame'],'j':e['target_frame'],'T':e['T_b_a'],'inliers':e['inliers'],'source':str(path)})
        inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'edges':len(best)})
    local=[]
    for path in ([] if a.no_local else sorted((root/'local-motion').glob('*.json'))):
        d=json.loads(path.read_text())
        if 'session_id' not in d or 'anchors' not in d:continue
        sid=d['session_id'];best={}
        for e in d['anchors']:
            if not e.get('bidirectional_verified'):continue
            j=e['target_frame']
            if j not in best or j-e['reference_frame']<j-best[j]['reference_frame']:best[j]=e
        for e in best.values():local.append({'a':sid,'b':sid,'i':e['reference_frame'],'j':e['target_frame'],'T':e['T_b_a'],'local':True,'sigma_m':max(.02,e['median_3d_error_m']),'source':str(path)})
        inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'edges':len(best)})
    odometry={}
    if a.odometry_root:
        for sid in poses:
            path=a.odometry_root/(sid+'.npz');d=np.load(path)
            assert d['poses'].shape==poses[sid].shape and np.allclose(d['timestamps'],times[sid],rtol=0,atol=1e-6)
            odometry[sid]=(d['poses'],d['valid'])
            inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'type':'measured_lidar_odometry'})
    evaluations={};groups={};positions={}
    for sid in poses:
        if sid==ref:continue
        ix=[k for k,e in enumerate(edges) if sid in (e['a'],e['b'])];evaluations[sid]=ix
        X=np.array([poses[sid][edges[k]['i'] if edges[k]['a']==sid else edges[k]['j'],:3,3] for k in ix]).reshape(-1,3);positions[sid]=X
        cells=np.floor(X[:,:2]/20).astype(int);groups[sid]=[np.flatnonzero(np.all(cells==c,axis=1)).tolist() for c in np.unique(cells,axis=0)]
    out=root/a.output_name;out.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256(json.dumps({'inputs':inputs,'manifest':manifest,'no_local':a.no_local,'robust_odometry':a.robust_odometry,'odometry_rotation_sigma':a.odometry_rotation_sigma,'odometry_translation_sigma':a.odometry_translation_sigma,'cross_sigma':a.cross_sigma,'cross_rotation_sigma':a.cross_rotation_sigma,'cross_huber':a.cross_huber,'script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    def run(fold, held_session=None):
        test={s:[n for k,g in enumerate(groups[s]) if k%3==fold for n in g] if fold>=0 and (held_session is None or held_session==s) else [] for s in evaluations}
        held={s:positions[s][ix] for s,ix in test.items()}
        fit=[e for e in edges if not blocked_edge(e,held,poses)]+intra+local
        initial=reachable_transforms(ref,fit,poses);active=set(initial)
        ids={s:set(range(0,len(P),60))|{len(P)-1} for s,P in poses.items() if s in active}
        for e in edges+intra+local:
            if e['a'] in active:ids[e['a']].add(e['i'])
            if e['b'] in active:ids[e['b']].add(e['j'])
        ids={s:sorted(v) for s,v in ids.items()};idx={};count=0
        for s,ii in ids.items():idx[s]={i:count+k for k,i in enumerate(ii)};count+=len(ii)
        graph=gtsam.NonlinearFactorGraph();v=gtsam.Values();lidar_edges=0;fallback_edges=0
        for s,ii in ids.items():
            for i,k in idx[s].items():v.insert(k,gtsam.Pose3(initial[s]@poses[s][i]))
            for i,j in zip(ii[:-1],ii[1:]):
                sigma=np.array([a.odometry_rotation_sigma]*3+[a.odometry_translation_sigma]*3)*np.sqrt(max(times[s][j]-times[s][i],.1))
                P=poses[s]
                if s in odometry and odometry[s][1][i:j+1].all():
                    P=odometry[s][0];lidar_edges+=1
                else:fallback_edges+=1
                odom_noise=gtsam.noiseModel.Diagonal.Sigmas(sigma)
                if a.robust_odometry:odom_noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),odom_noise)
                graph.add(gtsam.BetweenFactorPose3(idx[s][i],idx[s][j],gtsam.Pose3(np.linalg.inv(P[i])@P[j]),odom_noise))
        graph.add(gtsam.PriorFactorPose3(idx[ref][0],gtsam.Pose3(poses[ref][0]),gtsam.noiseModel.Isotropic.Sigma(6,1e-6)))
        for e in fit:
            if e['a'] not in active or e['b'] not in active:continue
            sigma=np.array([.01]*3+[e['sigma_m']]*3) if e.get('local') else np.array([a.cross_rotation_sigma]*3+[a.cross_sigma]*3)
            noise=gtsam.noiseModel.Diagonal.Sigmas(sigma)
            if a.cross_huber>0:noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(a.cross_huber),noise)
            graph.add(gtsam.BetweenFactorPose3(idx[e['a']][e['i']],idx[e['b']][e['j']],gtsam.Pose3(np.linalg.inv(e['T'])),noise))
        params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);res=gtsam.LevenbergMarquardtOptimizer(graph,v,params).optimize()
        def error(e):
            pred=np.linalg.inv(res.atPose3(idx[e['b']][e['j']]).matrix())@res.atPose3(idx[e['a']][e['i']]).matrix();actual=np.array(e['T'])
            return {'a':e['a'],'b':e['b'],'reference_frame':e['i'],'target_frame':e['j'],'error_m':float(np.linalg.norm(pred[:3,3]-actual[:3,3])),'rotation_deg':float(np.rad2deg(Rotation.from_matrix(pred[:3,:3].T@actual[:3,:3]).magnitude()))}
        scores={}
        for s,ix in test.items():
            es=[edges[evaluations[s][n]] for n in ix];vals=[error(e) for e in es if e['a'] in active and e['b'] in active]
            scores[s]={'expected_heldout':len(es),'heldout':vals}
        if fold<0:
            for s,ii in ids.items():
                Q=np.array([res.atPose3(idx[s][i]).matrix() for i in ii])
                result=interpolate_geometry(poses[s],times[s],ii,Q,odometry.get(s))
                np.savetxt(out/(s+'-poses.txt'),result.reshape(-1,16))
            (out/'fit-residuals.json').write_text(json.dumps([error(e) for e in edges if e['a'] in active and e['b'] in active],indent=2))
        return {'fold':fold,'scores':scores,'active_sessions':sorted(active),'training_edges':len(fit),'lidar_odometry_edges':lidar_edges,'fallback_visual_edges':fallback_edges,'robust_odometry':a.robust_odometry,'cross_huber':a.cross_huber,'odometry_rotation_sigma':a.odometry_rotation_sigma,'odometry_translation_sigma':a.odometry_translation_sigma,'initial_objective':graph.error(v),'final_objective':graph.error(res),'fingerprint':fingerprint}
    for held_session,fold in ([] if a.fit_only else [(s,f) for s in evaluations for f in range(3)])+[(None,-1)]:
        path=out/(f'{held_session}-fold-{fold}.json' if held_session else 'fold--1.json')
        if path.exists() and json.loads(path.read_text()).get('fingerprint')==fingerprint:continue
        start=time.monotonic();r=run(fold,held_session);r['elapsed_s']=time.monotonic()-start;path.write_text(json.dumps(r,indent=2));print('fold',held_session,fold,r['elapsed_s'],len(r['active_sessions']),flush=True)
    if a.fit_only:
        (out/'fit-inputs.json').write_text(json.dumps({'fingerprint':fingerprint,'input_files':inputs,'note':'Fit only; not a validation result'},indent=2))
        return
    results=[]
    for sid in evaluations:
        vals=[];expected=0
        for fold in range(3):
            row=json.loads((out/f'{sid}-fold-{fold}.json').read_text())['scores'][sid];vals+=row['heldout'];expected+=row['expected_heldout']
        errs=[v['error_m'] for v in vals];angles=[v['rotation_deg'] for v in vals];X=positions[sid];span=float(np.max(np.linalg.norm(X[:,None]-X[None,:],axis=2))) if len(X) else 0
        results.append({'session_id':sid,'expected':expected,'checked':len(vals),'median_m':float(np.median(errs)) if errs else None,'max_m':max(errs) if errs else None,'max_rotation_deg':max(angles) if angles else None,'spatial_groups':len(groups[sid]),'span_m':span,'passed':bool(errs and len(vals)==expected and len(groups[sid])>=3 and span>=30 and max(errs)<.3 and max(angles)<3),'checks':vals})
    (out/'validation.json').write_text(json.dumps({'sessions':results,'method':'Per-session validation: all cross-date edges incident within 10m of the selected session held-out region excluded; other sessions remain training support; three 20m-cell folds','fingerprint':fingerprint,'input_files':inputs,'edges':len(edges),'intra_loop_edges':len(intra),'measured_local_edges':len(local),'session_pairs':len({tuple(sorted((e['a'],e['b']))) for e in edges}),'limits':['Internal consistency, not surveyed accuracy','Different evaluation set from star-only baseline','No mesh or semantic promotion until independent depth and reconstruction checks']},indent=2))
    print('passed',sum(s['passed'] for s in results),'edges',len(edges),flush=True)

if __name__=='__main__':main()
