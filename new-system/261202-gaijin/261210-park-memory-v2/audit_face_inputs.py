"""Measure face-size, pose and sharpness gates on old person boxes without publishing faces."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ingestion import RGBDSource
from ledger import COLD, DB, connect, migrate
from person_memory import ArcFace, ingest, unit_vector


def similarity(a, b):
    common = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return common / max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-common)


def load_pairs(session):
    previous = []
    previous_index = None
    pairs = []
    with (session/'humans-detected.jsonl').open() as stream:
        for line in stream:
            data = json.loads(line)
            index = data['frame_index']
            boxes = []
            for human in data['humans']:
                box = human['bbox_xyxy']
                if human['class_name'] == 'person' and human['confidence'] >= .48 and min(box[2]-box[0], (box[3]-box[1])*.55) >= 69:
                    if not any(similarity(box, other) >= .55 for other in boxes):
                        boxes.append(box)
            if previous_index is not None and 0 < index-previous_index <= 3:
                for box in boxes:
                    hits = [(similarity(box, old), old) for old in previous]
                    hits = [(rate, old) for rate, old in hits if rate >= .55]
                    if len(hits) == 1:
                        priority = min(box[2]-box[0], hits[0][1][2]-hits[0][1][0])
                        pairs.append((priority, previous_index, hits[0][1], index, box))
            previous_index, previous = index, boxes
    return pairs


def inspect(session, face, limit, review_dir):
    start = time.monotonic()
    ranked = sorted(load_pairs(session), reverse=True)
    chosen = []
    used = set()
    for _, first, old_box, last, new_box in ranked:
        if first not in used and last not in used:
            chosen.append((first,old_box,last,new_box))
            used.update(range(max(0, first-3),last+4))
        if len(chosen) == limit:
            break
    result = Counter()
    result['candidate_pairs'] = len(ranked)
    result['tested_pairs'] = len(chosen)
    similarities = []
    passing_vectors = []
    for first, old_box, last, new_box in chosen:
        samples = []
        previews = []
        for index, box in ((first,old_box),(last,new_box)):
            image = cv2.imread(str(session/'rgb'/f'{index:06d}.png'))
            result['readable_frames'] += int(image is not None)
            # Visibility is deliberately bypassed for this diagnostic. It is required by the write entry point.
            seen = face.observe(image,[True]*5,100,box) if image is not None else None
            if seen:
                result['size_pose_sharpness_frames'] += 1
                samples.append(unit_vector(seen['embedding']))
                if review_dir is not None:
                    preview = make_preview(image, seen)
                    previews.append(preview)
        if len(samples) == 2:
            score = float(samples[0] @ samples[1])
            similarities.append(score)
            if score >= .7:
                result['two_frame_geometry_and_cosine'] += 1
                passing_vectors.append(samples[0])
                if review_dir is not None:
                    review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    cv2.imwrite(str(review_dir/f'{session.name}-{first}-{last}.png'),np.hstack(previews))
    return {'session_id':session.name,'counts':dict(result),
            'same_box_track_cosine_median':float(np.median(similarities)) if similarities else None,
            'landmark_occlusion_reviewed':False,'cross_session_ground_truth':False,
            'elapsed_s':round(time.monotonic()-start,2)}, passing_vectors


def make_preview(image, sample):
    left, top, right, bottom = [round(x) for x in sample['face_bbox_2d']]
    tile = cv2.resize(image[top:bottom,left:right],(192,192))
    for i, (u, v) in enumerate(sample['landmarks'],1):
        x,y = round((u-left)*192/(right-left)),round((v-top)*192/(bottom-top))
        cv2.drawMarker(tile,(x,y),(35,230,245),cv2.MARKER_CROSS,12,1)
        cv2.putText(tile,str(i),(x+5,y-4),cv2.FONT_HERSHEY_SIMPLEX,.38,(35,230,245),1)
    return tile


def apply_reviewed(face, db, cold):
    # These two sample tracks were visually checked for landmark occlusion.
    reviewed = {'20260813_152548': (124, 125), '20260827_151638': (5394, 5395)}
    reports = []
    for sid, (first, last) in reviewed.items():
        session = COLD / sid
        sources = RGBDSource(session, with_poses=True)
        with connect(db) as con:
            matrix = np.asarray(json.loads(con.execute('SELECT T_master_from_session FROM sessions WHERE session_id=?',
                                                      (sid,)).fetchone()[0]))
        pair = max(row for row in load_pairs(session) if (row[1], row[3]) == (first, last))
        samples = []
        for index, body_box in ((first, pair[2]), (last, pair[4])):
            rgb, depth = sources.read(index)
            image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            sample = face.observe(image,[True]*5,100,body_box)
            if sample is None:
                raise RuntimeError(f'Reviewed quality gate failed to reproduce in {sid}/{index}')
            left, top, right, bottom = sample['face_bbox_2d']
            u,v = round((left+right)/2),round((top+bottom)/2)
            roi = depth[v-2:v+3,u-2:u+3]
            valid = roi[np.isfinite(roi) & (roi >= .3) & (roi <= 8.5)]
            if len(valid) < 8:
                raise RuntimeError(f'Face depth support missing in {sid}/{index}')
            point = np.linalg.solve(sources.k,[u,v,1]) * float(np.median(valid))
            master = matrix @ sources.poses[index] @ np.append(point,1)
            samples.append({**sample,'frame':index,'position_m':master[:3].tolist()})
        event_ids = []
        if sid == '20260827_151638':
            # Confirmed on original frames 5390, 5395 and 5401: the tracked subject held the glass door.
            event_ids = ['event:20260827_151638:ep:005318-005467']
        result = ingest(sid,[{'track_id':f'reviewed:{first}-{last}','frames':samples,'event_ids':event_ids}], face.model_id,
                        db_path=db,cold_root=cold,enabled=True)
        reports.append({'session_id':sid,'frames':[first,last],'visibility_checked':True,'confirmed_events':event_ids,**result})
    with connect(db) as con:
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        entities = con.execute("SELECT count(*) FROM entities WHERE entity_type='person'").fetchone()[0]
        rows = con.execute('SELECT count(*) FROM face_samples').fetchone()[0]
        edges = {row['edge_type']:row['n'] for row in con.execute('''SELECT g.edge_type,count(*) n FROM graph_edges g
                                                                 JOIN entities e ON g.src_id=e.entity_id
                                                                 WHERE e.entity_type='person' GROUP BY g.edge_type''')}
    return {'temporary_database':db != DB,'results':reports,'person_entities':entities,'vector_rows':rows,
            'person_edges':edges}


def check_admission(face):
    with TemporaryDirectory(prefix='park-v2-face-smoke-') as temporary:
        scratch = Path(temporary)
        db = scratch / 'memory.sqlite3'
        migrate(db)
        return apply_reviewed(face,db,scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=50)
    parser.add_argument('--review-dir', type=Path, help='Temporary local contact sheets for occlusion review')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-admission', action='store_true', help='Exercise two reviewed samples in disposable storage')
    mode.add_argument('--publish-reviewed-two', action='store_true', help='Commit only the two visibility-reviewed tracks to the v2 ledger')
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error('Select at least one pair per session')
    cv2.setNumThreads(2)
    face = ArcFace(args.models)
    if args.publish_reviewed_two:
        print(json.dumps(apply_reviewed(face,DB,COLD),ensure_ascii=False,indent=2))
        return
    audited = [inspect(session,face,args.pairs,args.review_dir) for session in sorted(COLD.iterdir()) if session.is_dir()]
    rows = [row for row, _ in audited]
    cross = [float(a @ b) for i, (_, first) in enumerate(audited)
             for _, second in audited[i+1:] for a in first for b in second]
    report = {'model_id':face.model_id,'audit_only':True,'sessions':rows,
              'unlabeled_cross_session_pairs':len(cross),'cross_session_max_cosine':max(cross,default=None),
              'cross_session_pairs_over_0_70':sum(value >= .70 for value in cross)}
    if args.check_admission:
        report['reviewed_admission_check'] = check_admission(face)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
