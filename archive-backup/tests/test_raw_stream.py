"""Raw stream uses current pixels, bounded world-pose validity and inspectable evidence."""
import hashlib
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
from PIL import Image

from park_memory.online import OnlineMemory
from park_memory.raw_stream import RawStreamManager, prepare_reference, process_rgbd, save_image


class FakeTracker:
    def __init__(self, pose):
        self.pose = pose
        self.calls = []
    def process(self, rgb, depth, k, timestamp, frame_id):
        self.calls.append((timestamp, frame_id))
        return dict(world_T_camera=self.pose,localization=dict(
            status='localized' if self.pose is not None else 'unlocalized',
            version='current-visual-test',reason='current_pixels' if self.pose is not None else 'odometry_lost'),
            processing_ms=1.,odometry={'status':'tracked' if self.pose is not None else 'lost'})


class FakePerception:
    def __init__(self, with_deferred=False):
        self.with_deferred=with_deferred
    def process(self, rgb, frame_id, timestamp, **kwargs):
        def item(track,category,box):
            return dict(track_id=track,category=category,description=category.replace('_',' '),
                position=[0.,0.,2.],evidence=dict(frame_id=frame_id,observed_at=timestamp,
                    bbox=box,bbox_format='xyxy',bbox_source='current_mask',pixel=[10,10]))
        rows=[item('fire','fire_extinguisher',[5,6,15,18])]
        if self.with_deferred:
            rows.insert(0,item('wheel','wheel',[20,20,30,30]))
        return {'observations':rows,'timings':{'total_ms':2.}}


class RawStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.folder=Path(self.tmp.name)
        self.images=self.folder/'evidence';self.images.mkdir()
        self.memory=OnlineMemory(self.folder/'memory.sqlite3',coordinate_frame='first-map')
        self.rgb=np.full((48,64,3),127,np.uint8)
        self.depth=np.full((48,64),2.,np.float32)
        self.k=np.array([[50,0,32],[0,50,24],[0,0,1]],float)
    def tearDown(self):
        self.memory.close();self.tmp.cleanup()

    def process(self, tracker, perception, timestamp=100.,frame=0):
        return process_rgbd(self.memory,tracker,perception,self.rgb,self.depth,self.k,
                            timestamp,frame,'current-session',self.images)

    def test_lost_world_pose_stops_map_and_old_entity_updates(self):
        pose=np.eye(4);pose[0,3]=4.
        first=self.process(FakeTracker(pose.tolist()),FakePerception())
        eid=first['delta']['created_entity_ids'][0]
        self.assertEqual(first['packet']['observations'][0]['position'],[4.,0.,2.])
        before=self.memory.snapshot()
        lost=self.process(FakeTracker(None),FakePerception(),101.,5)
        self.assertIsNone(lost['packet']['camera_position'])
        self.assertEqual(lost['packet']['map_points'],[])
        self.assertIsNone(lost['packet']['observations'][0]['position'])
        self.assertEqual(self.memory.history(eid)['entity']['last_seen'],100.)
        self.assertEqual(self.memory.snapshot()['counts']['map_cells'],before['counts']['map_cells'])
        self.assertEqual(len(lost['delta']['quarantined_entity_ids']),1)
        self.assertEqual(lost['latest_frame']['frame_id'],5)
        self.assertEqual(lost['latest_frame']['observed_at'],101.)
        self.assertEqual(lost['latest_frame']['boxes'][0]['entity_id'],lost['delta']['quarantined_entity_ids'][0])

    def test_deferred_observation_cannot_steal_active_box_entity_id(self):
        tracker=FakeTracker(np.eye(4).tolist())
        result=self.process(tracker,FakePerception(with_deferred=True))
        self.assertEqual(result['delta']['mission']['deferred'],1)
        fire_id=result['delta']['created_entity_ids'][0]
        boxes={row['track_id']:row for row in result['latest_frame']['boxes']}
        self.assertIsNone(boxes['wheel']['entity_id'])
        self.assertEqual(boxes['fire']['entity_id'],fire_id)
        self.assertEqual(boxes['fire']['bbox_xyxy'],[5,6,15,18])
        self.assertEqual(tracker.calls,[(100.,0)])
        self.assertFalse(result['packet']['source']['query_pose_files_used'])
        image_path=Path(result['packet']['observations'][1]['evidence']['rgb_path'])
        self.assertTrue(image_path.is_file())
        self.assertEqual(hashlib.sha256(image_path.read_bytes()).hexdigest(),
                         result['latest_frame']['image_url'].split('/')[-1])

    def test_reference_seed_contains_only_first_session_native_geometry(self):
        reference=self.folder/'reference';reference.mkdir()
        for name in ('rgb','depth','pose'):(reference/name).mkdir()
        Image.fromarray(self.rgb).save(reference/'rgb/000000.png')
        np.save(reference/'depth/000000.npy',self.depth)
        pose=np.eye(4);pose[0,3]=1.
        np.savetxt(reference/'pose/poses.txt',pose)
        (reference/'timestamps.json').write_text('[10]')
        (reference/'camera_info.json').write_text(json.dumps({'intrinsics':self.k.tolist()}))
        def packet(session):
            return dict(session_id=session,frame_id=0,timestamp=10.,observations=[dict(
                track_id='first-fire',category='fire_extinguisher',description='fire extinguisher',
                position=[999,999,999],evidence=dict(frame_id=0,pixel=[32,24],current_patch_depth_m=2.,observed_at=10.))])
        seed=self.folder/'seed.ndjson'
        seed.write_text('\n'.join(json.dumps(packet(session)) for session in ('historical-first','held-out-query')))
        config=dict(reference_dataset=str(reference),reference_session='historical-first',
            query_dataset=str(self.folder/'must-not-be-read'),query_session='held-out-query',
            seed_file=str(seed),coordinate_frame='native-first')
        output=self.folder/'raw-stream'
        database=prepare_reference(config,output)
        with OnlineMemory(database,coordinate_frame='native-first') as memory:
            result=memory.snapshot()
            self.assertEqual(len(result['sessions']),1)
            self.assertEqual(result['sessions'][0]['session_id'],'historical-first')
            self.assertEqual(result['entities'][0]['position'],[1.,0.,2.])
            self.assertTrue(result['entities'][0]['evidence']['historical_reference_only'])
            eid=result['entities'][0]['entity_id']
        (output/'config.json').write_text(json.dumps(config))
        manager=RawStreamManager(self.folder)
        before=database.read_bytes()
        history=manager.history(eid)
        self.assertEqual(database.read_bytes(),before)
        self.assertEqual(history['entity']['safety_priority'],'critical')
        frame=history['evidence_frames'][0]
        self.assertEqual(frame['frame_id'],0)
        self.assertEqual(frame['points'][0]['pixel'],[32,24])
        self.assertEqual((frame['image_width'],frame['image_height']),(64,48))
        self.assertTrue(frame['archive'])
        self.assertEqual(frame['session_id'],'historical-first')
        self.assertIsNone(frame['offset_s'])
        self.assertFalse(frame['same_replay_session'])
        self.assertEqual(frame['entity_id'],eid)
        self.assertEqual(history['first_evidence_frame'],history['latest_evidence_frame'])
        self.assertEqual(history['observations'][0]['overlay_frame'],frame)
        self.assertTrue(manager.resource(frame['image_url'].split('/')[-1]).is_file())

    def test_resource_rejects_paths_and_serves_only_opaque_image_keys(self):
        manager=RawStreamManager(self.folder)
        manager.folder.mkdir()
        evidence=manager.folder/'evidence';evidence.mkdir()
        image,key=save_image(evidence,self.rgb)
        self.assertEqual(manager.resource(key),image)
        for bad in ('../memory.sqlite3','/etc/passwd','a'*63,'a'*65,'G'*64,key+'.jpg'):
            self.assertIsNone(manager.resource(bad))
        outside=self.folder/'outside.jpg';outside.write_bytes(b'private')
        (evidence/('a'*64+'.jpg')).symlink_to(outside)
        self.assertIsNone(manager.resource('a'*64))

    def test_start_is_idempotent_while_running_and_completed_artifacts_survive(self):
        manager=RawStreamManager(self.folder);manager.folder.mkdir()
        manager.config_path.write_text('{}')
        process=Mock();process.pid=42424
        original_read_bytes=Path.read_bytes
        def read_bytes(path):
            if str(path)=='/proc/42424/cmdline':
                return b'\0'.join(str(value).encode() for value in [
                    '/fixture/python','-m','park_memory.raw_stream','--config',manager.config_path,'--run',manager.run_dir])+b'\0'
            return original_read_bytes(path)
        with patch('park_memory.raw_stream.subprocess.Popen',return_value=process) as launch, \
                patch.object(RawStreamManager,'_process_start_ticks',return_value='123'), \
                patch.object(Path,'read_bytes',read_bytes):
            first=manager.start(); first_dir=manager.run_dir
            marker=first_dir/'prior-history.txt';marker.write_text('retained')
            again=manager.start()
            self.assertEqual(launch.call_count,1)
            self.assertEqual(manager.run_dir,first_dir)
            self.assertTrue(first['running']);self.assertTrue(again['running'])
            record=json.loads((manager.folder/'current.json').read_text())
            self.assertEqual(record['worker_pid'],42424)
            self.assertEqual(record['worker_start_ticks'],'123')
            restored_running=RawStreamManager(self.folder)
            self.assertTrue(restored_running.status()['running'])
            self.assertEqual(restored_running.start()['worker_pid'],42424)
            self.assertEqual(launch.call_count,1)
            with patch('park_memory.raw_stream.os.kill') as kill:
                restored_running.stop()
                kill.assert_called_once_with(42424,signal.SIGTERM)
            (first_dir/'status.json').write_text(json.dumps({'status':'completed','running':False}))
            restored=RawStreamManager(self.folder)
            self.assertEqual(restored.status()['status'],'completed')
            self.assertEqual(restored.run_dir,first_dir)
            self.assertEqual(marker.read_text(),'retained')
            self.assertEqual(restored.status()['branch_purpose'],'causal_validation_replay')
        if manager.log:manager.log.close()

    def test_reused_pid_or_other_command_is_never_stopped(self):
        manager=RawStreamManager(self.folder);manager.folder.mkdir()
        run_dir=manager.folder/'run-fixture';run_dir.mkdir()
        (run_dir/'status.json').write_text(json.dumps({'status':'running','running':True}))
        (manager.folder/'current.json').write_text(json.dumps({
            'run_id':run_dir.name,'worker_pid':42424,'worker_start_ticks':'123'}))
        exact=b'\0'.join(str(v).encode() for v in [
            '/fixture/python','-m','park_memory.raw_stream','--config',manager.config_path,'--run',run_dir])+b'\0'
        for command,ticks in ((b'/fixture/python\0unrelated.py\0','123'),(exact,'456')):
            with self.subTest(command=command,ticks=ticks), \
                    patch.object(Path,'read_bytes',return_value=command), \
                    patch.object(RawStreamManager,'_process_start_ticks',return_value=ticks), \
                    patch('park_memory.raw_stream.os.kill') as kill:
                self.assertFalse(manager.status()['running'])
                self.assertEqual(manager.stop()['status'],'stopped')
                kill.assert_not_called()

    def test_status_keeps_cumulative_run_changes_and_hides_baseline_flags(self):
        manager=RawStreamManager(self.folder);manager.folder.mkdir()
        run=manager.folder/'run-test';run.mkdir()
        with OnlineMemory(run/'live.sqlite3',coordinate_frame='first-map') as memory:
            delta=memory.ingest(dict(session_id='source-run-test',frame_id=0,timestamp=100.,
                coordinate_frame='first-map',localization={'status':'localized'},
                observations=[dict(track_id='fire',category='fire_extinguisher',description='red fire extinguisher',position=[0,0,2])]))
            eid=delta['created_entity_ids'][0]
            event=dict(event_id='change-outside-recent-window',entity_id=eid,session_id='source-run-test',
                type='position_difference',timestamp=100.,before=[0,0,2],after=[1,0,2],status='candidate')
            memory.db.execute('INSERT INTO online_events VALUES (?,?,?,?)',(event['event_id'],eid,100.,json.dumps(event)))
            memory.db.commit()
            state=memory.snapshot(event_limit=0)
            state['entities'].append(dict(entity_id='old-only',last_session_id='first'))
        (manager.folder/'current.json').write_text(json.dumps({'run_id':'run-test'}))
        (run/'status.json').write_text(json.dumps(dict(status='stopped',running=False,run_id='run-test',source_session='source',state=state)))
        before=(run/'live.sqlite3').read_bytes()
        result=manager.status();entities={e['entity_id']:e for e in result['state']['entities']}
        self.assertTrue(entities[eid]['has_change'])
        self.assertTrue(entities[eid]['observed_this_run'])
        self.assertFalse(entities['old-only']['observed_this_run'])
        self.assertFalse(entities['old-only']['has_change'])
        self.assertEqual((run/'live.sqlite3').read_bytes(),before)

    def test_alias_history_uses_canonical_ids_and_only_archived_images(self):
        manager=RawStreamManager(self.folder);manager.folder.mkdir()
        images=manager.folder/'evidence';images.mkdir()
        image,key=save_image(images,self.rgb)
        def packet(frame,session,status='localized'):
            return dict(session_id=session,frame_id=frame,timestamp=float(frame),coordinate_frame='first-map',
                localization={'status':status,'version':'first-map'},observations=[dict(
                    track_id='fire',category='fire_extinguisher',description='red fire extinguisher',
                    dimensions=[.3,.3,.7],position=[0.,0.,2.],
                    evidence=dict(sha256=key,rgb_path=str(image),frame_id=frame,observed_at=float(frame),
                                  bbox=[5,6,15,18],image_width=64,image_height=48))])
        with OnlineMemory(manager.folder/'baseline.sqlite3',coordinate_frame='first-map') as memory:
            eid=memory.ingest(packet(1,'history'))['created_entity_ids'][0]
            qid=memory.ingest(packet(2,'current','unlocalized'))['quarantined_entity_ids'][0]
            delta=memory.ingest(packet(3,'current'))
            self.assertEqual(delta['reused_entity_ids'],[eid])
            history=manager.history(qid)
        self.assertEqual(history['requested_entity_id'],qid)
        self.assertEqual(history['entity']['entity_id'],eid)
        self.assertEqual(len(history['evidence_frames']),3)
        self.assertEqual(history['first_evidence_frame']['session_id'],'history')
        self.assertEqual(history['latest_evidence_frame']['observed_at'],3.)
        for frame in history['evidence_frames']:
            self.assertTrue(frame['archive'])
            self.assertEqual(frame['boxes'][0]['entity_id'],eid)
            self.assertFalse(frame['boxes'][0]['identity_confirmed'])
        image.unlink()
        unavailable=manager.history(qid)
        self.assertEqual(unavailable['evidence_frames'],[])
        self.assertIsNone(unavailable['first_evidence_frame'])
        self.assertTrue(all(obs['overlay_frame'] is None for obs in unavailable['observations']))


if __name__=='__main__':unittest.main()
