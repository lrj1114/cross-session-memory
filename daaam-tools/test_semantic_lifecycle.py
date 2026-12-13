"""Regression tests for lost integer IDs and pinned assignment snapshot ownership."""
import json,logging,queue,threading,time,unittest
from types import SimpleNamespace
from daaam.assignment.models import AssignmentTask,AssignmentResult
from daaam.assignment.schemas import assignment_task_to_json,json_to_assignment_task
from daaam.assignment.workers.min_frames import MinFramesAssignmentWorker
from daaam.pipeline.models import MinimalCorrection
from daaam.pipeline.orchestrator import PipelineOrchestrator
from daaam.tracking.models import SimplifiedTrack
import numpy as np

class LifecycleRegression(unittest.TestCase):
 def test_json_ids_preserve_completed_caption(self):
  track=SimplifiedTrack(id=0,bbox=np.array([1,2,30,40]),depth_valid=True,region_area=100,median_depth=1)
  task=AssignmentTask([[track]],(100,100),{0:0},{0:MinimalCorrection(semantic_id=0,semantic_label='a glass door',confidence=1)},[],1)
  decoded=json_to_assignment_task(assignment_task_to_json(task))
  self.assertEqual(decoded.object_labels[0],0);self.assertEqual(decoded.corrections[0].semantic_label,'a glass door')
  worker=MinFramesAssignmentWorker.__new__(MinFramesAssignmentWorker);worker.min_obs_per_track=1;worker.N_masks_per_batch=8;worker.worker_logger=logging.getLogger('test')
  self.assertIsNone(worker.process_assignment_task(decoded))
  decoded.corrections[0].semantic_label='unknown'
  self.assertEqual(worker.process_assignment_task(decoded)[0].track_ids,[0])
 def test_empty_assignment_releases_reservation(self):
  orch=PipelineOrchestrator.__new__(PipelineOrchestrator);orch._state_lock=threading.RLock();orch._stop_group_processing=False
  orch.selected_groups_queue=queue.Queue();orch.selected_groups_queue.put(AssignmentResult(12,[]));orch._assignment_inflight={12:{'track_ids':{9},'frame_ids':{12}}};orch.pending_track_ids={9};orch.logger=logging.getLogger('test');orch._semantic_event=lambda *a,**kw:None
  thread=threading.Thread(target=orch._group_processor_loop);thread.start()
  for _ in range(100):
   if not orch._assignment_inflight:break
   time.sleep(.005)
  orch._stop_group_processing=True;thread.join(1)
  self.assertFalse(orch.pending_track_ids);self.assertFalse(orch._assignment_inflight);self.assertFalse(thread.is_alive())
 def test_snapshot_survives_until_assignment_ack(self):
  orch=PipelineOrchestrator.__new__(PipelineOrchestrator);orch._state_lock=threading.RLock();orch.frame_count=1000;orch.config=SimpleNamespace(grounding=SimpleNamespace(query_interval_frames=10));orch._processed_snapshot_ids={1};orch.frame_snapshots={1:object(),2:object()};orch.frame_snapshot_assignments={1:1,2:1};orch._assignment_inflight={1:{'frame_ids':{1}}};orch.logger=logging.getLogger('test')
  orch._cleanup_stale_snapshots();self.assertEqual(set(orch.frame_snapshots),{1})
  orch._assignment_inflight.clear();orch._cleanup_stale_snapshots();self.assertFalse(orch.frame_snapshots)
class OOMRetryRegression(unittest.TestCase):
 def test_failed_batch_retries_without_losing_semantic_ids(self):
  import torch
  from daaam.grounding.workers.dam_grounding import DAMGroundingWorkerMultiImage
  from daaam.pipeline.models import PromptRecord
  class FakeDAM:
   def query_multi_image_multi_mask(self,image_mask_pairs,**kwargs):
    if len(image_mask_pairs)>1:raise torch.cuda.OutOfMemoryError('test batch exceeds memory')
    return [['A clearly visible test object.'] for _ in image_mask_pairs]
  w=DAMGroundingWorkerMultiImage.__new__(DAMGroundingWorkerMultiImage);w.config={};w.worker_id='test';w.worker_logger=logging.getLogger('test');w.dam_agent=FakeDAM();w.save_grounding_images=False;w.compute_full_image_description=False;w.sentence_embedding_handler=None;w.total_masks=2
  w.aggregated_records=[PromptRecord(np.zeros((32,32,3),dtype='uint8'),[SimpleNamespace(id=i,segmentation=np.ones((32,32),dtype=bool))],{i:100+i},frame_id=i,request_id='request-'+str(i)) for i in [1,2]]
  out=w._process_aggregated_batch();self.assertEqual({x.semantic_id for x in out},{101,102});self.assertEqual({x.request_id for x in out},{'request-1','request-2'});self.assertFalse(w.aggregated_records)

if __name__=='__main__':unittest.main()
