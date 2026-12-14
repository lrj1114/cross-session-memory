"""Read-only per-recording evidence and RGB-D reconstruction of archived native maps.

This does not rerun SLAM/DAM or reconstruct an unavailable online write log.
"""
from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading

import numpy as np


class EpisodeHistory:
    def __init__(self, folder, runtime=None):
        self.folder = Path(folder)/'episode-history'
        self.runtime = Path(runtime or '/home/jialianzheng/daaam-runtime')
        self.lock = threading.RLock()
        self._loaded = None
        self._geometry = OrderedDict()
        self._tracks = OrderedDict()
        self._baselines = {}
        self._shared_poses = {}

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        pointer = json.loads((self.runtime/'park-memory-current.json').read_text())
        dbpath = (self.runtime/pointer['database']).resolve()
        with sqlite3.connect(dbpath.as_uri()+'?mode=ro', uri=True) as db:
            sessions = sorted([json.loads(r[0]) for r in db.execute('SELECT payload FROM sessions')], key=lambda s:s['first'])
            observations = [json.loads(r[0]) for r in db.execute('SELECT payload FROM observations')]
            events = [json.loads(r[0]) for r in db.execute('SELECT payload FROM events')]
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'change_events' in tables:
                # The legacy event table also contains these; IDs deduplicate.
                events += [json.loads(r[0]) for r in db.execute('SELECT payload FROM change_events')]
            self.locations = {r[0]: json.loads(r[1]) for r in db.execute(
                'SELECT observation_id,payload FROM location_audits')} if 'location_audits' in tables else {}
        self.database = str(dbpath)
        audit_path = dbpath.parent/'coordinate-audit.json'
        self.coordinate_audit = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
        self.sessions = {s['id']:s for s in sessions}
        self.observations = {o['id']:o for o in observations}
        self.events = list({e['id']:e for e in events}.values())
        self._loaded = sessions
        return sessions

    def catalog(self):
        with self.lock:
            sessions = self._load()
            rows = []
            for i,s in enumerate(sessions):
                obs = [o for o in self.observations.values() if o['session_id']==s['id']]
                events = [e for e in self.events if e['session_id']==s['id']]
                rows.append(dict(id=s['id'], number=i+1, first=s['first'], last=s['last'],
                    duration_s=s['last']-s['first'], frames=s.get('frames'), observations=len(obs),
                    events=len(events), changes=sum(e['id'].startswith('transition-') for e in events),
                    method='历史 DAAAM 单期识别存档', native_dam_replay=s['id']=='20260914_111154'))
            return dict(sessions=rows, database=self.database, mode='read_only_archival_reconstruction',
                note='逐期原始图像、原生位姿、最终观测和事件归档；不是当年的逐帧推理/写入日志。新版原生 DAM 完整运行仅第26期。',
                map_lineage='各期原生地图独立建立；园区总地图是26期联合位姿与RGB-D共同融合。不能把最终融合面当作第25期或任一期当时已建成的地图。')

    def _session(self, sid):
        self._load()
        if sid not in self.sessions:
            raise KeyError('unknown recording')
        return self.sessions[sid]

    def _track(self, sid):
        if sid in self._tracks:
            return self._tracks[sid]
        session = self._session(sid)
        dataset = Path(session['dataset'])
        stamps = np.asarray(json.loads((dataset/'timestamps.json').read_text()), dtype=float)
        poses = np.loadtxt(dataset/'pose/poses.txt').reshape(-1,4,4)
        if len(stamps)!=len(poses) or np.any(np.diff(stamps)<0):
            raise ValueError('native pose/timestamp mismatch')
        self._tracks[sid] = (dataset, stamps, poses)
        while len(self._tracks)>3: self._tracks.popitem(last=False)
        return dataset, stamps, poses

    def state(self, sid, at=0., *, mode='observed'):
        with self.lock:
            s = self._session(sid)
            if not math.isfinite(float(at)):
                raise ValueError('finite time required')
            if mode not in {'observed', 'available'}:
                raise ValueError('unknown timeline mode')
            at = min(max(0., float(at)), s['last']-s['first'])
            cutoff = s['first']+at
            dataset, stamps, poses = self._track(sid)
            frame = max(0,min(len(stamps)-1,bisect_right(stamps,cutoff)-1))
            pose = poses[frame]
            step = max(1,len(stamps)//600)
            indices = list(range(0,frame+1,step))
            if not indices or indices[-1]!=frame: indices.append(frame)
            trajectory = [poses[i,:3,3].tolist() if np.isfinite(poses[i]).all() else None for i in indices]
            # Final fused centroids/captions are archival annotations, not causal measurements.
            # Strict mode respects the actual session-end availability of the layer import.
            visible = [o for o in self.observations.values() if o['session_id']==sid and o.get('last') is not None
                       and o['last']<=cutoff and (mode!='available' or s['last']<=cutoff)]
            from .inspection_focus import inspection_fields
            fields = ('id','entity_id','category','description','position','coordinate_frame','position_scope',
                      'first','last','representative_frame','representative_time','identity_status','safety_relevant')
            objects = [{**{k:o.get(k) for k in fields}, 'image_url':'/api/episodes/evidence/'+o['id'],
                        'available_at':s['last'], 'annotation_mode':'final_archived_annotation',
                        'name':self._name(o), **inspection_fields(o),
                        'shared_position':self.locations.get(o['id'],{}).get('shared_position')} for o in visible]
            events = []
            for e in self.events:
                if e['session_id']!=sid or e['end']>cutoff or (mode=='available' and s['last']>cutoff): continue
                refs = list(dict.fromkeys(e.get('observation_ids',[])+[e.get('source_observation_id'),e.get('target_observation_id')]))
                evidence = [self.observations[r] for r in refs if r in self.observations]
                if any(o.get('last',float('inf'))>cutoff for o in evidence if o['session_id']==sid): continue
                row = {k:v for k,v in e.items() if k not in ('evidence','atomic_observations')}
                row.update(available_at=s['last'], evidence=[dict(id=o['id'],session_id=o['session_id'],
                    description=o.get('description'),image_url='/api/episodes/evidence/'+o['id']) for o in evidence],
                    memory_kind='change_candidate' if e['id'].startswith('transition-') else 'observation_episode')
                from .memory_presentation import event_presentation
                row.update(event_presentation(row,evidence))
                events.append(row)
            firsts = []
            for o in objects:
                firsts.append(dict(type='archive_record',label='归档观测可查看',time=o['last']-s['first'],
                    observation_id=o['id'], entity_id=o['entity_id'],name=o['name'],
                    available_at=s['last'], note='原生轨迹结束时间；不是原始写入墙钟时间'))
            position = pose[:3,3].tolist() if np.isfinite(pose).all() else None
            forward = pose[:2,2]
            length = np.linalg.norm(forward)
            info = json.loads((dataset/'camera_info.json').read_text())
            k = np.asarray(info['intrinsics']); width=info.get('width',640)
            if sid not in self._baselines:
                prior = [o for o in self.observations.values() if self.sessions[o['session_id']]['last'] < s['first']]
                cells = {}
                for o in prior:
                    point = self.locations.get(o['id'],{}).get('shared_position')
                    if point is None or not inspection_fields(o)['inspection_visible']: continue
                    key = tuple(math.floor(v/2) for v in point[:2])
                    cell = cells.setdefault(key, {'position':[0.,0.,0.], 'count':0})
                    cell['position'] = [a+b for a,b in zip(cell['position'],point)]
                    cell['count'] += 1
                for cell in cells.values(): cell['position'] = [v/cell['count'] for v in cell['position']]
                self._baselines[sid] = dict(sessions=sum(v['last']<s['first'] for v in self.sessions.values()),
                    observations=len(prior),cells=list(cells.values()),
                    note='前期巡检观测的共同坐标摘要；2米聚合计数为记录数，未确认跨期实物去重。')
            if sid not in self._shared_poses:
                path = self.runtime/'unified-registration-road-core-20261113/joint'/(sid+'-poses.txt')
                shared = np.loadtxt(path).reshape(-1,4,4) if path.is_file() else None
                expected = self.coordinate_audit.get('session_provenance',{}).get(sid,{}).get('shared_pose_sha256')
                if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    shared = None
                self._shared_poses[sid] = shared if shared is not None and len(shared)==len(stamps) else None
            shared = self._shared_poses[sid]
            shared_camera = None
            shared_trajectory = []
            if shared is not None:
                shared_pose = shared[frame]
                if np.isfinite(shared_pose).all():
                    f = shared_pose[:2,2]; norm = np.linalg.norm(f)
                    shared_camera = dict(position=shared_pose[:3,3].tolist(),forward=(f/norm).tolist() if norm>1e-6 else None,
                        hfov_deg=math.degrees(math.atan(k[0,2]/k[0,0])+math.atan((width-k[0,2])/k[0,0])))
                shared_trajectory = [shared[i,:3,3].tolist() if np.isfinite(shared[i]).all() else None for i in indices]
            return dict(session_id=sid,time=at,frame_id=frame,source_time_s=float(stamps[frame]-s['first']),
                source_image_url=f'/api/episodes/frame/{sid}/{frame}',objects=objects,events=sorted(events,key=lambda e:e['end']),
                memory_writes=sorted(firsts,key=lambda r:r['time']), trajectory=trajectory,
                camera=dict(position=position,forward=(forward/length).tolist() if length>1e-6 else None,
                    hfov_deg=math.degrees(math.atan(k[0,2]/k[0,0])+math.atan((width-k[0,2])/k[0,0])),source='archived_native_pose'),
                map_axes=[0,1],coordinate_frame=s['coordinate_frame'],mode=mode,
                source=dict(dataset=str(dataset),pose_path=str(dataset/'pose/poses.txt'),map_root=s.get('map_root')),
                prior_memory=self._baselines[sid],shared_camera=shared_camera,shared_trajectory=shared_trajectory,
                counts=dict(observations=len(objects),entities=len({o['entity_id'] for o in objects}),events=len(events),
                    changes=sum(e['memory_kind']=='change_candidate' for e in events)))

    @staticmethod
    def _name(o):
        names={'person':'行人','vehicle':'车辆','barrier':'隔离设施','fire_equipment':'消防设施','sign':'标识','door':'出入口','bench':'长椅','unselected':'其他区域'}
        return names.get(o['category'],o['category'])

    def frame_resource(self, sid, frame):
        s = self._session(sid)
        frame = int(frame)
        if frame<0 or frame>=s.get('frames',0): raise ValueError('frame outside recording')
        return Path(s['dataset'])/'rgb'/f'{frame:06d}.png'

    def evidence_resource(self, oid):
        self._load()
        o = self.observations[oid]
        # Only paths already registered in this read-only snapshot are exposed.
        value = o.get('rgb_path')
        return Path(value) if value else None

    def geometry(self, sid, at):
        """Sampled cumulative native RGB-D projection, using no images after cutoff."""
        from PIL import Image
        import cv2
        with self.lock:
            s = self._session(sid)
            at = float(at)
            if not math.isfinite(at): raise ValueError('finite time required')
            dataset, stamps, poses = self._track(sid)
            duration = s['last']-s['first']
            stage = min(20,max(0,int(20*max(0.,min(duration,at))/max(.001,duration)+1e-8)))
            cutoff = s['first']+duration*stage/20
            pose_path=dataset/'pose/poses.txt'
            signature=hashlib.sha256(pose_path.read_bytes()+(dataset/'camera_info.json').read_bytes()
                +(dataset/'timestamps.json').read_bytes()+str(dataset).encode()+b'progressive-native-v1').hexdigest()[:16]
            cache=self.folder/sid/signature;cache.mkdir(parents=True,exist_ok=True)
            target=cache/f'{stage:02d}.png';meta=target.with_suffix('.json')
            if target.is_file() and meta.is_file(): return json.loads(meta.read_text()),target
            key=(sid,signature)
            if key not in self._geometry:
                k=np.asarray(json.loads((dataset/'camera_info.json').read_text())['intrinsics'])
                batches=[]
                for i in range(0,len(stamps),max(1,len(stamps)//120)):
                    if not np.isfinite(poses[i]).all(): continue
                    depth=np.load(dataset/'depth'/f'{i:06d}.npy');rgb=cv2.imread(str(dataset/'rgb'/f'{i:06d}.png'))
                    if rgb is None: continue
                    yy,xx=np.mgrid[0:depth.shape[0]:7,0:depth.shape[1]:7];z=depth[yy,xx]
                    good=np.isfinite(z)&(z>.3)&(z<18);xx,yy,z=xx[good],yy[good],z[good]
                    camera=np.column_stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z))
                    world=camera@poses[i,:3,:3].T+poses[i,:3,3]
                    batches.append((float(stamps[i]),i,world[:,:2],rgb[yy,xx,::-1]))
                self._geometry[key]=batches
                while len(self._geometry)>2:self._geometry.popitem(last=False)
            batches=self._geometry[key]
            all_points=np.concatenate([b[2] for b in batches]);lo=all_points.min(axis=0);hi=all_points.max(axis=0)
            scale=1/.18;size=np.ceil((hi-lo)*scale).astype(int)+1
            image=Image.new('RGBA',tuple(size),(237,243,242,0));array=np.asarray(image).copy()
            past=[b for b in batches if b[0]<=cutoff]
            if past:
                points=np.concatenate([b[2] for b in past]);colors=np.concatenate([b[3] for b in past])
                pixels=np.column_stack(((points[:,0]-lo[0])*scale,(hi[1]-points[:,1])*scale)).astype(int)
                keys,inv=np.unique(pixels,axis=0,return_inverse=True);count=np.bincount(inv)
                color=np.column_stack([np.bincount(inv,weights=colors[:,i])/count for i in range(3)])
                array[keys[:,1],keys[:,0],:3]=color.astype(np.uint8);array[keys[:,1],keys[:,0],3]=200
            image=Image.fromarray(array);temporary=target.with_suffix('.tmp.png');image.save(temporary);temporary.replace(target)
            data=dict(bounds=[*lo.tolist(),*hi.tolist()],stage=stage,through_time_s=max(0.,cutoff-s['first']),
                last_source_frame=past[-1][1] if past else None,sampled_frames=len(past),total_sampled_frames=len(batches),
                image_url=f'/api/episodes/map-image/{sid}/{stage}',coordinate_frame=s['coordinate_frame'],
                pose_sha256=hashlib.sha256(pose_path.read_bytes()).hexdigest(),
                source='same_session_archived_rgbd_and_native_poses',
                note='按归档位姿重建的采集进程，每5%更新；非原始SLAM中间快照。最终离线优化位姿本身可能使用后续帧。范围固定，未采集区域保持空白。')
            meta.write_text(json.dumps(data,ensure_ascii=False));return data,target
