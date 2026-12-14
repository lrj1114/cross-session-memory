"""Worker counters and timings include work outside the perception callback."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from park_memory.online import OnlineMemory
from park_memory import raw_stream


class Clock:
    def __init__(self):self.now=10.
    def perf_counter(self):return self.now
    def advance(self,seconds):self.now+=seconds
    def time(self):return 1_800_000_000.+self.now


class RawWorkerTests(unittest.TestCase):
    def run_fixture(self, *, paced, stop_after=None, backend='thread'):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);dataset=root/'source';dataset.mkdir()
        (dataset/'rgb').mkdir();(dataset/'depth').mkdir();(root/'evidence').mkdir()
        rgb=np.full((24,32,3),127,np.uint8)
        for frame in range(3):
            Image.fromarray(rgb).save(dataset/'rgb'/f'{frame:06d}.png')
            np.save(dataset/'depth'/f'{frame:06d}.npy',np.full((24,32),2,np.float32))
        (dataset/'timestamps.json').write_text('[100, 100.05, 100.10]')
        (dataset/'camera_info.json').write_text(json.dumps({'intrinsics':[[20,0,16],[0,20,12],[0,0,1]]}))
        baseline=root/'baseline.sqlite3'
        with OnlineMemory(baseline,coordinate_frame='first-map'):
            pass
        config=root/'config.json'
        config.write_text(json.dumps(dict(coordinate_frame='first-map',query_session='current',
            reference_session='first',query_dataset=str(dataset),landmarks='fixture',localization_weights='fixture',
            perception_backend=backend)))
        clock=Clock();handlers={};processed=[];publications=[]
        models_loaded=[]
        original_read=cv2.imread;original_atomic=raw_stream.atomic_json;original_snapshot=raw_stream.preview_snapshot
        def read_image(path):
            self.assertEqual(models_loaded,['historical_localizer'])
            clock.advance(.01)
            return original_read(path)
        def snapshot(memory,**kwargs):
            clock.advance(.03)
            return original_snapshot(memory,**kwargs)
        def publish(path,data):
            clock.advance(.04)
            original_atomic(path,data)
            publications.append(json.loads(Path(path).read_text()))
        def build_localizer(*args,**kwargs):
            clock.advance(.2)
            def preload():
                models_loaded.append('historical_localizer')
                clock.advance(.1)
            return SimpleNamespace(db=SimpleNamespace(execute=lambda query:[('first',)]),close=Mock(),_load=preload)
        def process(memory,tracker,perception,rgb,depth,k,timestamp,frame,session,images,executor):
            clock.advance(.02)
            packet=dict(session_id=session,frame_id=frame,timestamp=timestamp,coordinate_frame='first-map',
                localization={'status':'localized','version':'test'},camera_position=[float(frame),0.,0.],
                observations=[dict(track_id='same-fire',category='fire_extinguisher',description='fire extinguisher',
                                   position=[float(frame),0.,2.],evidence={'frame_id':frame})])
            delta=memory.ingest(packet,mission='safety')
            processed.append(frame)
            if len(processed)==stop_after:
                handlers[raw_stream.signal.SIGTERM](raw_stream.signal.SIGTERM,None)
            return dict(packet=packet,delta=delta,latency_ms=20.,timings={'memory_ms':1.},
                pose={'localization':packet['localization'],'odometry':{'status':'tracked'}},
                latest_frame={'frame_id':frame,'observed_at':timestamp,'boxes':[],'points':[]})
        class Event:
            flag=stop_after==0
            def set(self):self.flag=True
            def is_set(self):return self.flag
            def wait(self,seconds):clock.advance(seconds);return self.flag
        remote=SimpleNamespace(ready={'pid':12345,'device':'cuda:1','startup_s':.3},shutdown=Mock())
        with ExitStack() as stack:
            stack.enter_context(patch.object(raw_stream,'time',clock))
            stack.enter_context(patch.object(raw_stream,'threading',SimpleNamespace(Event=Event)))
            stack.enter_context(patch.object(raw_stream.signal,'signal',lambda number,handler:handlers.__setitem__(number,handler)))
            stack.enter_context(patch.object(raw_stream,'prepare_reference',return_value=baseline))
            stack.enter_context(patch.object(raw_stream,'process_rgbd',side_effect=process))
            stack.enter_context(patch.object(raw_stream,'preview_snapshot',side_effect=snapshot))
            stack.enter_context(patch.object(raw_stream,'atomic_json',side_effect=publish))
            stack.enter_context(patch.object(cv2,'imread',side_effect=read_image))
            stack.enter_context(patch('park_memory.online_localization.LearnedLandmarkLocalizer',side_effect=build_localizer))
            stack.enter_context(patch('park_memory.online_localization.StreamingRGBDTracker',
                side_effect=lambda localizer,session,**kwargs:SimpleNamespace(session_id=session)))
            stack.enter_context(patch('park_memory.realtime_perception.SafetyPerception',return_value=object()))
            remote_constructor=stack.enter_context(patch('park_memory.perception_worker.SpawnSafetyPerception',return_value=remote))
            raw_stream.run_worker(config,root/'run-test',paced=paced)
            self.assertEqual(remote_constructor.call_count,1 if backend=='process' else 0)
        if backend=='process':remote.shutdown.assert_called_once_with(wait=True)
        result=json.loads((root/'run-test/status.json').read_text())
        frames=[json.loads(line) for line in (root/'run-test/frames.ndjson').read_text().splitlines()]
        with OnlineMemory(root/'run-test/live.sqlite3',coordinate_frame='first-map') as memory:
            persisted=memory.snapshot()
        return result,frames,persisted,publications

    def test_stop_before_publish_interval_reports_final_committed_frame(self):
        result,frames,persisted,publications=self.run_fixture(paced=False,stop_after=2)
        self.assertEqual(result['status'],'stopped')
        self.assertFalse(result['running'])
        self.assertEqual(result['processed_frames'],2)
        self.assertEqual(result['localized_frames'],2)
        self.assertEqual(result['latest_frame']['frame_id'],1)
        self.assertEqual(result['metrics_frame_id'],1)
        self.assertEqual(result['publication_frame_id'],1)
        self.assertEqual(result['metrics_completed_frames'],2)
        self.assertEqual(result['state']['counts']['observations_this_run'],2)
        self.assertEqual(result['state']['counts']['observations'],persisted['counts']['observations'])
        self.assertEqual(result['state']['camera_position'],[1.,0.,0.])
        self.assertEqual(result['state']['entities'][0]['last_seen'],100.05)
        self.assertEqual([p['processed_frames'] for p in publications if p['status']=='running'],[1])
        self.assertEqual(result['latency_ms'],20.)
        self.assertGreaterEqual(result['startup_s'],.27-1e-9)
        self.assertGreater(result['frame_total_p95_ms'],result['latency_p95_ms'])
        self.assertAlmostEqual(frames[0]['frame_total_ms'],100.,places=6)
        self.assertAlmostEqual(frames[1]['frame_total_ms'],30.,places=6)
        self.assertAlmostEqual(result['final_snapshot_ms'],30.,places=6)
        self.assertAlmostEqual(result['final_publication_ms'],70.,places=6)
        self.assertIsNone(result['source_to_memory_ms'])
        self.assertIsNone(result['source_to_publish_ms'])
        self.assertTrue(all(frame['source_to_memory_ms'] is None for frame in frames))
        self.assertAlmostEqual(result['fps'],2/result['wall_s'])

    def test_completed_paced_stream_reports_age_through_actual_publication(self):
        result,frames,persisted,_=self.run_fixture(paced=True)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['processed_frames'],3)
        self.assertEqual(result['metrics_completed_frames'],3)
        self.assertEqual(result['state']['counts']['observations_this_run'],3)
        self.assertEqual(result['state']['counts']['observations'],persisted['counts']['observations'])
        self.assertEqual(result['latest_frame']['frame_id'],2)
        self.assertGreater(result['source_to_publish_ms'],result['source_to_memory_ms'])
        self.assertGreater(result['source_to_publish_p95_ms'],result['latency_p95_ms'])
        self.assertAlmostEqual(frames[0]['source_to_memory_ms'],30.,places=6)
        self.assertAlmostEqual(frames[0]['source_to_publish_ms'],100.,places=6)
        self.assertAlmostEqual(result['frame_total_p95_ms'],np.percentile([f['frame_total_ms'] for f in frames],95))
        self.assertAlmostEqual(result['source_to_memory_p95_ms'],np.percentile([f['source_to_memory_ms'] for f in frames],95))
        self.assertEqual(result['dropped_frames'],0)

    def test_stop_before_first_frame_has_an_exact_empty_snapshot(self):
        result,frames,persisted,_=self.run_fixture(paced=True,stop_after=0)
        self.assertEqual(result['status'],'stopped')
        self.assertEqual(frames,[])
        self.assertEqual(result['processed_frames'],0)
        self.assertEqual(result['metrics_completed_frames'],0)
        self.assertEqual(result['state']['counts']['observations'],persisted['counts']['observations'])
        self.assertEqual(result['state']['counts']['observations_this_run'],0)
        self.assertIsNone(result['state']['camera_position'])
        self.assertIsNone(result['latency_ms'])
        self.assertIsNone(result['frame_total_p95_ms'])
        self.assertIsNone(result['source_to_publish_ms'])
        self.assertNotIn('latest_frame',result)

    def test_process_backend_is_preloaded_before_the_stream_clock(self):
        result,frames,_,_=self.run_fixture(paced=False,backend='process')
        self.assertEqual(result['perception_backend'],'process')
        self.assertEqual(result['perception_worker']['pid'],12345)
        self.assertEqual(result['perception_worker']['device'],'cuda:1')
        self.assertGreaterEqual(result['startup_s'],.37-1e-9)
        self.assertEqual(len(frames),3)


if __name__=='__main__':unittest.main()
