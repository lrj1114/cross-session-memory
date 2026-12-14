"""Display-only motion estimates from a saved run's own causal odometry.

Recover a rigid map/local transform from PAST synchronized accepted positions.
No interpolation, future anchors, query pose files or memory writes are used.
An estimate never changes the archived localization/observation acceptance gate.
"""
from collections import Counter, deque
import math
import numpy as np


def trajectory_discontinuities(rows, *, correction_threshold_m=1., merge_gap_s=1.):
    """Describe real display discontinuities; never generate connecting positions.

    An estimate -> accepted-pose jump is a coordinate correction, not observed
    walking. Nearby invalid-motion bursts form one inspectable loss interval.
    Initial frames before the first anchor are initialization, not a missing leg.
    """
    events = []; gaps = []; pending = None; previous = None
    for row in rows:
        if row.get('position') is None:
            if pending is None and previous is not None:
                pending = dict(kind='tracking_gap', start_s=row['time'], end_s=row['time'],
                    first_frame=row['frame_id'], last_frame=row['frame_id'],
                    before_position=previous['position'], after_position=None, missing_frames=0)
            if pending is not None:
                pending.update(end_s=row['time'], last_frame=row['frame_id'])
                pending['missing_frames'] += 1
            previous = None
            continue
        if pending is not None:
            pending.update(after_position=row['position'], end_s=row['time'])
            if gaps and pending['start_s']-gaps[-1]['end_s'] <= merge_gap_s:
                last = gaps[-1]
                last.update(end_s=pending['end_s'], last_frame=pending['last_frame'],
                            after_position=pending['after_position'],
                            missing_frames=last['missing_frames']+pending['missing_frames'])
            else:
                gaps.append(pending)
            pending = None
        if (previous is not None and previous.get('position') is not None
                and previous.get('estimated') and not row.get('estimated')):
            distance = math.dist(previous['position'], row['position'])
            if distance > correction_threshold_m:
                events.append(dict(kind='map_correction', start_s=previous['time'], end_s=row['time'],
                    first_frame=previous['frame_id'], last_frame=row['frame_id'],
                    before_position=previous['position'], after_position=row['position'], distance_m=distance))
        previous = row
    if pending is not None: gaps.append(pending)
    events.extend(gaps)
    for i, event in enumerate(sorted(events, key=lambda x:x['start_s'])):
        event.update(id='route-'+str(i+1), duration_s=event['end_s']-event['start_s'],
                     display_only=True, connection_drawn=False)
    return sorted(events, key=lambda x:x['start_s'])


def rigid_alignment(local, world):
    local, world = np.asarray(local, float), np.asarray(world, float)
    if len(local)<3 or not np.isfinite(local).all() or not np.isfinite(world).all(): return None
    a, b = local-local.mean(0), world-world.mean(0)
    u, singular, vt = np.linalg.svd(a.T@b)
    # Two independent directions determine a rigid rotation. Straight or
    # stationary samples alone must not choose an arbitrary tilt.
    if singular[1] < max(1e-9,singular[0]*1e-7): return None
    rotation = vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    translation = world[-1]-rotation@local[-1]
    residual = np.linalg.norm(local@rotation.T+translation-world,axis=1)
    if residual.max()>.03: return None
    return rotation,translation,float(residual.max())


def derive_motion_display(frames, timeline, axes=(0,1), *, max_age_s=60., max_distance_m=60.):
    estimates={};pairs=deque(maxlen=80);anchor_key=None;alignment=None;last_verified=None;last_motion=None
    trusted=Counter();gaps=[];gap_start=None;total=0;first_time=None;last_time=None;previous_frame=None
    for frame in frames:
        fid=int(frame['frame_id']);row=timeline.get(fid);total+=1
        if row is None: continue
        at=float(row['timestamp'])
        if not math.isfinite(at) or (last_time is not None and (at<=last_time or fid<=previous_frame)):
            raise ValueError('saved motion must have finite, increasing frame IDs and sensor timestamps')
        first_time=at if first_time is None else first_time;last_time=at;previous_frame=fid
        motion=frame.get('odometry') or {};loc=frame.get('localization') or {};epoch=motion.get('epoch')
        raw=motion.get('local_T_camera');local=np.asarray(raw,float) if raw is not None else None
        valid=(motion.get('status')=='tracked' and isinstance(epoch,int) and not isinstance(epoch,bool)
            and local is not None and local.shape==(4,4) and np.isfinite(local).all())
        position=row.get('camera_position');camera=row.get('camera') or {}
        verified=position is not None and loc.get('status')=='localized'
        trusted[loc.get('reason','unknown')]+=1
        if not verified and gap_start is None:gap_start=(fid,at)
        if verified and gap_start is not None:
            gaps.append(dict(first_frame=gap_start[0],last_frame=fid-1,start_s=gap_start[1]-first_time,duration_s=at-gap_start[1]));gap_start=None
        verification_at=loc.get('last_visual_verification_at')
        has_anchor=isinstance(verification_at,(int,float)) and math.isfinite(verification_at) and verification_at<=at
        key=(epoch,verification_at)
        if verified and valid:
            if not has_anchor:
                pairs.clear();alignment=None;last_verified=None;anchor_key=None;continue
            if key!=anchor_key:pairs.clear();alignment=None;anchor_key=key
            pairs.append((local[:3,3].copy(),np.asarray(position,float)))
            fit=rigid_alignment([p[0] for p in pairs],[p[1] for p in pairs])
            if fit is not None:
                rot,shift,residual=fit;forward=(rot@local[:3,2])[list(axes)];length=np.linalg.norm(forward)
                observed=np.asarray(camera.get('forward') or [],float)
                if length>1e-6 and observed.shape==(2,) and np.linalg.norm(forward/length-observed)<.04:alignment=fit
            last_verified=dict(frame_id=fid,timestamp=at,epoch=epoch,travelled=float(motion.get('travelled_distance_m',0.)),
                verification_at=verification_at,verification_distance=float(loc.get('anchor_distance_m') or 0.),
                hfov_deg=camera.get('hfov_deg'))
        elif valid and alignment is not None and last_verified and epoch==last_verified['epoch']:
            age=at-last_verified['verification_at'];distance=float(motion.get('travelled_distance_m',0.))-last_verified['travelled']
            # A native pose must also be plausible relative to its last accepted
            # local output, including when a rejected interval was skipped.
            continuous=(last_motion is not None and last_motion['epoch']==epoch and at>last_motion['at']
                and np.linalg.norm(local[:3,3]-last_motion['position'])<=4*(at-last_motion['at'])+.15)
            visual_distance=distance+last_verified['verification_distance']
            if continuous and 0<=age<=max_age_s and 0<=visual_distance<=max_distance_m:
                rot,shift,residual=alignment;world=rot@local[:3,3]+shift;forward=(rot@local[:3,2])[list(axes)];length=np.linalg.norm(forward)
                if length>1e-6:
                    world_pose=np.eye(4);world_pose[:3,:3]=rot@local[:3,:3];world_pose[:3,3]=world
                    estimates[fid]=dict(position=world.tolist(),forward=(forward/length).tolist(),hfov_deg=last_verified['hfov_deg'],
                        world_T_camera=world_pose.tolist(),
                        source='saved_causal_odometry_estimate',estimated=True,verified=False,frame_id=fid,timestamp=at,
                        reference_frame_id=last_verified['frame_id'],map_verification_age_s=age,
                        anchor_age_s=at-last_verified['timestamp'],travelled_since_reference_m=distance,
                        travelled_since_visual_anchor_m=visual_distance,
                        alignment_residual_m=residual,epoch=epoch,scope='display_only_not_memory_or_relocalization',future_frames_used=False)
        if valid:last_motion=dict(at=at,position=local[:3,3].copy(),epoch=epoch)
        elif motion.get('status')=='warming_up':last_motion=None
        if last_verified and epoch!=last_verified['epoch']:
            pairs.clear();alignment=None;last_verified=None;last_motion=None;anchor_key=None
    if gap_start is not None:gaps.append(dict(first_frame=gap_start[0],last_frame=max(timeline),start_s=gap_start[1]-first_time,duration_s=last_time-gap_start[1]))
    verified_count=sum(row.get('camera_position') is not None for row in timeline.values())
    return estimates,dict(total_frames=total,verified_frames=verified_count,estimated_frames=len(estimates),
        without_current_pose_frames=total-verified_count-len(estimates),map_localization_gap_count=len(gaps),
        gaps=gaps,reason_counts=dict(trusted),max_estimate_verification_age_s=max_age_s,max_estimate_distance_m=max_distance_m,
        note='Estimates continue measured local motion in the last recovered map transform; unverified drift remains possible. No offline query poses or memory writes.')
