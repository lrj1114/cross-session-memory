"""Real spawn/IPC tests using an importable CPU fixture, with no CUDA models."""
import multiprocessing
import os
import time
import unittest

import numpy as np

from park_memory.perception_worker import SpawnSafetyPerception


class EchoPerception:
    def __init__(self, **options):self.options=options
    def process(self,rgb,frame_id,timestamp,*,depth=None,camera_intrinsics=None):
        if frame_id==99:
            raise ValueError('intentional CPU detector failure')
        if frame_id==96:
            os._exit(7)
        time.sleep(.03)
        return dict(frame_id=frame_id+1 if frame_id==98 else frame_id,
            timestamp=timestamp+.1 if frame_id==97 else timestamp,
            observations=[],timings={'total_ms':30.},first_pixel=rgb[0,0].tolist(),
            first_depth=float(depth[0,0]) if depth is not None else None,
            worker_pid=os.getpid(),device=self.options['device'])


class FailingStartup:
    def __init__(self,**options):raise RuntimeError('intentional model startup failure')


class PerceptionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((16,24,3),42,np.uint8)
        self.depth=np.full((16,24),2,np.float32)

    def test_spawn_copies_current_arrays_and_bounds_the_inflight_frame(self):
        worker=SpawnSafetyPerception(device='cpu',model_factory=EchoPerception,startup_timeout_s=30.)
        self.addCleanup(worker.shutdown)
        self.assertEqual(worker.context.get_start_method(),'spawn')
        self.assertNotEqual(worker.ready['pid'],os.getpid())
        self.assertEqual(worker.ready['torch_threads'],2)
        self.assertEqual(worker.ready['cv_threads'],2)
        future=worker.submit(worker.process,self.rgb,1,100.,depth=self.depth)
        self.rgb[:]=7;self.depth[:]=9
        with self.assertRaisesRegex(RuntimeError,'already in flight'):
            worker.submit(worker.process,self.rgb,2,101.)
        result=future.result(timeout=5.)
        self.assertEqual(result['first_pixel'],[42,42,42])
        self.assertEqual(result['first_depth'],2.)
        self.assertEqual(result['frame_id'],1)
        self.assertEqual(result['timestamp'],100.)
        self.assertEqual(result['device'],'cpu')
        self.assertGreaterEqual(result['timings']['perception_submit_ms'],0.)
        self.assertGreaterEqual(result['timings']['perception_roundtrip_ms'],30.)
        self.assertIs(future.result(),result)
        self.assertEqual(worker.process(self.rgb,2,101.,depth=self.depth)['first_pixel'],[7,7,7])
        worker.shutdown()
        self.assertFalse(worker.process_handle.is_alive())
        with self.assertRaisesRegex(RuntimeError,'closed'):
            worker.process(self.rgb,3,102.)

    def test_detector_errors_and_wrong_source_results_cannot_be_silently_used(self):
        with SpawnSafetyPerception(device='cpu',model_factory=EchoPerception,startup_timeout_s=30.) as worker:
            for frame,reason in ((99,'intentional CPU detector failure'),(98,'different source frame'),
                                 (97,'different source frame')):
                with self.subTest(frame=frame),self.assertRaisesRegex(RuntimeError,reason):
                    worker.process(self.rgb,frame,100.)
            self.assertEqual(worker.process(self.rgb,100,101.)['frame_id'],100)

    def test_startup_error_returns_without_detached_process(self):
        before={p.pid for p in multiprocessing.active_children()}
        with self.assertRaisesRegex(RuntimeError,'intentional model startup failure'):
            SpawnSafetyPerception(device='cpu',model_factory=FailingStartup,startup_timeout_s=30.)
        self.assertEqual({p.pid for p in multiprocessing.active_children()},before)

    def test_abrupt_child_exit_is_reported_and_shutdown_does_not_hang(self):
        with SpawnSafetyPerception(device='cpu',model_factory=EchoPerception,startup_timeout_s=30.) as worker:
            future=worker.submit(worker.process,self.rgb,96,100.)
            with self.assertRaisesRegex(RuntimeError,'closed its connection|exited'):
                future.result(timeout=5.)


if __name__=='__main__':unittest.main()
