"""Current measured DAAAM masks/tracks, with optional legacy DINO labels.

Native mode exports all measured masks for asynchronous DAAAM selection and
DAM description in native_semantics. No saved captions, query poses or future
frames are read. Legacy mode detects eight facility categories. All model
semantics and track links remain hypotheses rather than confirmed identities.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import time

import numpy as np

MODEL_PATH = Path('/home/jialianzheng/daaam-runtime/models/grounding-dino-tiny')
CATEGORIES = (
    ('fire_extinguisher', 'fire extinguisher'),
    ('fire_hydrant', 'fire hydrant'),
    ('fire_cabinet', 'fire hose cabinet'),
    ('drain', 'drain grate'),
    ('manhole_cover', 'manhole cover'),
    ('barrier', 'road barrier'),
    ('traffic_cone', 'traffic cone'),
    ('electrical_box', 'electrical cabinet'),
)
PROMPT = '. '.join(label for _, label in CATEGORIES) + '.'
# These are model score gates, not calibrated probabilities. More conservative
# gates on red-marked fire equipment avoid treating an arbitrary small pole or
# sign cabinet as an established fire asset.
CATEGORY_THRESHOLDS = dict(fire_extinguisher=.32, fire_hydrant=.60, fire_cabinet=.45,
    drain=.25, manhole_cover=.30, barrier=.35, traffic_cone=.30, electrical_box=.40)


def box_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(size))
    union = float(np.prod(np.maximum(0, a[2:] - a[:2])) + np.prod(np.maximum(0, b[2:] - b[:2])) - intersection)
    return intersection / union if union > 0 else 0.


def _category(label):
    words = re.sub(r'\s+', ' ', label.lower().strip())
    candidates = [(category, text) for category, text in CATEGORIES if text in words]
    # A joined phrase such as "fire extinguisher fire hydrant" is ambiguous.
    return candidates[0][0] if len(candidates) == 1 else None


class GroundedSafetyDetector:
    def __init__(self, device='cuda:0', short_side=640, threshold=.25, model_path=MODEL_PATH):
        import torch
        from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device, self.threshold, self.torch = device, threshold, torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.short_side = int(short_side)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        config.disable_custom_kernels = True
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_path, config=config, local_files_only=True).to(device).eval()

    def detect(self, rgb):
        from PIL import Image
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode='RGB')
        inputs = self.processor(images=image, text=PROMPT, return_tensors='pt',
            size={'shortest_edge': self.short_side, 'longest_edge': int(self.short_side*1.667)}).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs.input_ids, threshold=self.threshold, text_threshold=.22,
            target_sizes=[(image.height, image.width)])[0]
        rows = []
        for box, score, label in zip(result['boxes'].cpu().tolist(), result['scores'].cpu().tolist(), result['text_labels']):
            category = _category(label)
            box = np.clip(box, [0,0,0,0], [image.width,image.height,image.width,image.height]).tolist()
            if (category and score >= max(self.threshold, CATEGORY_THRESHOLDS[category])
                    and box[2]-box[0] >= 3 and box[3]-box[1] >= 3):
                rows.append(dict(bbox=box, score=float(score), category=category, raw_label=label))
        kept = []
        for row in sorted(rows, key=lambda value: value['score'], reverse=True):
            if not any(box_iou(row['bbox'], old['bbox']) > .45 for old in kept):
                kept.append(row)
        return kept


class SafetyPerception:
    """One ordered RGB-D stream. No concurrent calls and no hidden input queue.

    ``process`` can be fed frames as they arrive. A caller with bounded latency
    may discard old *unprocessed* frames and report that decision explicitly.
    Heavy dependencies are imported only when real models are constructed.
    """
    def __init__(self, device='cuda:0', detector_interval_s=.5, detector_short_side=640,
                 *, semantic_ttl_s=1.5, segmenter=None, tracker=None, detector=None,
                 detector_tracker=None, semantic_model='grounding_dino'):
        self.device = device
        if semantic_model not in {'grounding_dino', 'daaam_native_dam'}:
            raise ValueError('unknown semantic model')
        self.semantic_model = semantic_model
        native = semantic_model == 'daaam_native_dam'
        self.detector_interval_s = float(detector_interval_s)
        self.semantic_ttl_s = float(semantic_ttl_s)
        if self.detector_interval_s <= 0 or self.semantic_ttl_s <= 0:
            raise ValueError('detector interval and semantic TTL must be positive')
        if segmenter is None or tracker is None or (not native and detector_tracker is None):
            from daaam.config import SegmentationConfig, TrackingConfig
            from daaam.segmentation.services import SegmentationService
            from daaam.tracking.services import TrackingService
            if segmenter is None:
                segmenter = SegmentationService(SegmentationConfig(
                    model_name='fastsam/FastSAM-x.pt', device=device,
                    min_mask_region_area=60, imgsz=(384,640)))
            if tracker is None:
                tracker = TrackingService(TrackingConfig(device=device, with_reid=native,
                    track_buffer=30 if native else 10,
                    reid_weights='/home/jialianzheng/DAAAM/checkpoints/reid_weights/clip_general.pt', reid_half=native))
            if not native and detector_tracker is None:
                detector_tracker = TrackingService(TrackingConfig(device=device, with_reid=False, track_buffer=5))
                # Grounding scores have a different scale to FastSAM scores.
                # Keep their true values; configure the tracker rather than
                # making detection confidence appear higher than it is.
                native = detector_tracker.tracker.tracker
                native.track_high_thresh = .24
                native.new_track_thresh = .24
                native.track_low_thresh = .10
        self.segmenter, self.tracker = segmenter, tracker
        self.detector_tracker = detector_tracker
        self.detector = None if native else (detector or GroundedSafetyDetector(device, detector_short_side))
        self._last_timestamp = None
        self._last_detector_timestamp = -math.inf
        self._semantics = {}
        self.frames_processed = 0

    def _synchronize(self):
        if str(self.device).startswith('cuda'):
            import torch
            torch.cuda.synchronize(self.device)

    def process(self, rgb, frame_id, timestamp, *, depth=None, camera_intrinsics=None):
        rgb = np.asarray(rgb)
        timestamp = float(timestamp)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('RGB must be an H x W x 3 uint8 image')
        if not math.isfinite(timestamp) or (self._last_timestamp is not None and timestamp <= self._last_timestamp):
            raise ValueError('frame timestamps must increase within a perception stream')
        if depth is not None and np.asarray(depth).shape != rgb.shape[:2]:
            raise ValueError('depth must be aligned to the current RGB image')
        if camera_intrinsics is not None:
            camera_intrinsics = np.asarray(camera_intrinsics, float).reshape(3,3)
            if not np.isfinite(camera_intrinsics).all() or min(camera_intrinsics[0,0], camera_intrinsics[1,1]) <= 0:
                raise ValueError('valid camera intrinsics required')
        started = time.perf_counter()
        detections, masks = self.segmenter.segment(rgb)
        self._synchronize()
        segmented = time.perf_counter()
        tracks = self.tracker.update(np.asarray(detections, np.float32).reshape(-1,6), rgb)
        tracked = time.perf_counter()
        current = []
        for track in np.asarray(tracks).reshape(-1,8):
            mask_index = int(track[7])
            if not 0 <= mask_index < len(masks):
                continue
            mask = np.asarray(masks[mask_index], bool)
            if mask.shape != rgb.shape[:2] or not np.any(mask):
                continue
            yy, xx = np.nonzero(mask)
            # The tracker rectangle may be predicted; export the measured
            # current mask's extent instead.
            current.append(dict(track_id='daaam-'+str(int(track[4])), mask=mask,
                bbox=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]))
        if self.semantic_model == 'daaam_native_dam':
            # All measured tracks are eligible for DAAAM's native selection;
            # a text detector's eight classes must not gate caption requests.
            observations = []
            for track in current:
                row = dict(track, category='unknown', score=None,
                    bbox_source='current_daaam_mask', semantic_source_frame_id=None,
                    semantic_observed_at=None)
                observation = self._observation(row, rgb, depth, camera_intrinsics, frame_id, timestamp)
                observation.update(category='unknown', description='',
                    attributes={'semantic_status':'awaiting_dam_description','visibility':'observed'})
                observation['evidence']['semantic_method'] = 'daaam_native_pending'
                observations.append(observation)
            self._last_timestamp = timestamp
            self.frames_processed += 1
            return dict(frame_id=frame_id, timestamp=timestamp, observations=observations,
                semantic_backend='daaam_native_dam', detector_ran=False,
                native_tracks=[dict(track_id=t['track_id'], bbox=t['bbox'],
                    mask_bits=np.packbits(t['mask']), mask_shape=t['mask'].shape) for t in current],
                frames_processed=self.frames_processed, mask_count=len(masks), tracked_mask_count=len(current),
                timings=dict(segmentation_ms=(segmented-started)*1000,
                    tracking_ms=(tracked-segmented)*1000, total_ms=(time.perf_counter()-started)*1000))
        run_detector = timestamp-self._last_detector_timestamp >= self.detector_interval_s-1e-6
        fresh_rows, matched_tracks = [], set()
        if run_detector:
            fresh_rows = self.detector.detect(rgb)
            self._synchronize()
            self._last_detector_timestamp = timestamp
            detector_input = np.asarray([[*row['bbox'],row['score'],
                next(i for i,(kind,_) in enumerate(CATEGORIES) if kind==row['category'])]
                for row in fresh_rows], np.float32).reshape(-1,6)
            dino_tracks = np.asarray(self.detector_tracker.update(detector_input, rgb)).reshape(-1,8)
            detector_ids = {int(row[7]): 'grounded-'+str(int(row[4])) for row in dino_tracks}
            for index, row in enumerate(fresh_rows):
                matches = sorted(((box_iou(row['bbox'], track['bbox']), track) for track in current
                    if track['track_id'] not in matched_tracks), key=lambda item:item[0], reverse=True)
                track = matches[0][1] if matches and matches[0][0] >= .30 and (
                    len(matches)==1 or matches[0][0]-matches[1][0] >= .05) else None
                semantic = {**row, 'semantic_source_frame_id':frame_id, 'semantic_observed_at':timestamp}
                if track is not None:
                    row['track_id'], row['mask'] = track['track_id'], track['mask']
                    matched_tracks.add(track['track_id'])
                    self._semantics[track['track_id']] = semantic
                else:
                    row['track_id'] = detector_ids.get(index, f'grounded-unconfirmed-{frame_id}-{index}')
                    row['mask'] = None
                row.update(semantic_source_frame_id=frame_id, semantic_observed_at=timestamp,
                           bbox_source='current_grounding_dino_detection')
        detector_done = time.perf_counter()
        output_rows = list(fresh_rows)
        for track in current:
            semantic = self._semantics.get(track['track_id'])
            if track['track_id'] in matched_tracks or not semantic:
                continue
            if timestamp-semantic['semantic_observed_at'] > self.semantic_ttl_s:
                continue
            if any(box_iou(track['bbox'], fresh['bbox']) > .35 for fresh in fresh_rows):
                continue
            output_rows.append({**semantic, **track, 'bbox_source':'current_daaam_mask_with_tracked_semantics'})
        # Release old semantic records even if the underlying tracker never
        # emits a terminated-track callback.
        self._semantics = {key:value for key,value in self._semantics.items()
                           if timestamp-value['semantic_observed_at'] <= self.semantic_ttl_s}
        distinct_rows = []
        for row in sorted(output_rows, key=lambda item:item['score'], reverse=True):
            if not any(row['category']==old['category'] and box_iou(row['bbox'],old['bbox'])>.45
                       for old in distinct_rows):
                distinct_rows.append(row)
        observations = [self._observation(row, rgb, depth, camera_intrinsics, frame_id, timestamp)
                        for row in distinct_rows]
        self._last_timestamp = timestamp
        self.frames_processed += 1
        ended = time.perf_counter()
        return dict(frame_id=frame_id, timestamp=timestamp, observations=observations,
            detector_ran=run_detector, frames_processed=self.frames_processed,
            mask_count=len(masks), tracked_mask_count=len(current),
            timings=dict(segmentation_ms=(segmented-started)*1000, tracking_ms=(tracked-segmented)*1000,
                detector_ms=(detector_done-tracked)*1000 if run_detector else 0.,
                evidence_ms=(ended-detector_done)*1000, total_ms=(ended-started)*1000))

    @staticmethod
    def _observation(row, rgb, depth, k, frame_id, timestamp):
        h,w = rgb.shape[:2]
        box = [float(v) for v in row['bbox']]
        mask = row.get('mask')
        region = np.zeros((h,w), bool)
        x0,y0,x1,y1 = np.clip(np.rint(box), [0,0,0,0], [w,h,w,h]).astype(int)
        region[y0:y1,x0:x1] = True
        if mask is not None:
            region &= mask
        if not region.any():
            region[y0:y1,x0:x1] = True
        yy,xx = np.nonzero(region)
        pixel = [float(np.median(xx)),float(np.median(yy))] if len(xx) else [(box[0]+box[2])/2,(box[1]+box[3])/2]
        position, dimensions = None, None
        if depth is not None and k is not None:
            depth = np.asarray(depth)
            yy,xx = np.nonzero(region & np.isfinite(depth) & (depth>.3) & (depth<12))
            if len(xx) >= 20:
                stride = max(1,len(xx)//400)
                xx,yy = xx[::stride],yy[::stride]
                z = depth[yy,xx]
                # Reject background depth outliers before estimating a point.
                median = float(np.median(z)); keep = np.abs(z-median) <= max(.15,median*.08)
                xx,yy,z = xx[keep],yy[keep],z[keep]
                if len(z) >= 10:
                    points = np.column_stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z))
                    position = np.median(points,axis=0).tolist()
                    dimensions = np.maximum(.01,np.quantile(points,.9,axis=0)-np.quantile(points,.1,axis=0)).tolist()
                    nearest = int(np.argmin(np.linalg.norm(points-np.asarray(position),axis=1)))
                    pixel = [int(xx[nearest]),int(yy[nearest])]
        colors = rgb[region]
        embedding = None
        if len(colors):
            hist = np.concatenate([np.histogram(colors[:,c],bins=16,range=(0,256))[0] for c in range(3)]).astype(float)
            embedding = (hist/max(np.linalg.norm(hist),1)).tolist()
        return dict(track_id=row['track_id'], category=row['category'],
            description=next((text for kind,text in CATEGORIES if kind==row['category']), ''),
            position=position, dimensions=dimensions, embedding=embedding, embedding_kind='rgb_histogram_48',
            attributes={'semantic_status':'model_detection_unverified','visibility':'observed'},
            evidence=dict(frame_id=frame_id,observed_at=timestamp,available_at=timestamp,
                sensor_timestamp=timestamp,bbox=box,bbox_format='xyxy',bbox_source=row['bbox_source'],
                image_width=w,image_height=h,pixel=pixel,detector_score=row['score'],
                semantic_source_frame_id=row['semantic_source_frame_id'],
                semantic_observed_at=row['semantic_observed_at'],
                semantic_method='local_grounding_dino_tiny_facility_prompt',
                position_method='current_rgbd_region_unprojection',embedding_kind='rgb_histogram_48',
                coordinate_frame='camera',identity_confirmed=False))
