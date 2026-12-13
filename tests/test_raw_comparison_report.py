"""Comparison reports keep source scopes and runtime measurements distinct."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1]/'scripts/report_raw_comparison.py'
SPEC = importlib.util.spec_from_file_location('raw_comparison_report', MODULE)
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


class RawComparisonReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.dataset = self.folder/'rgbd'
        self.dataset.mkdir()
        self.metadata = self.folder/'metadata.json'
        self.metadata.write_text(json.dumps(dict(profiles=dict(color='1280x720@30',depth='848x480@30'))))
        (self.dataset/'export-report.json').write_text(json.dumps(dict(frames=4, duration_s=.3,
            stride=3, image_scale=.5, source_color_frames_seen=12)))
        (self.folder/'comparison.json').write_text(json.dumps(dict(session_id='query',
            baseline_run='old',native_run='new',source_dataset=str(self.dataset))))

    def make_run(self, name, ids, *, complete=True, frontier=None, native=False):
        root = self.folder/name
        root.mkdir()
        status = dict(status='completed' if complete else 'running',running=not complete,
            source_session='query',processed_frames=len(ids),dropped_frames=0,input_frames=4,
            metrics_frame_id=frontier if frontier is not None else max(ids),
            fps=2., startup_s=10., semantic_model='daaam_native_dam' if native else 'grounding_dino')
        if complete:
            status['wall_s'] = 2.
        (root/'status.json').write_text(json.dumps(status))
        with (root/'frames.ndjson').open('w') as stream:
            for frame in ids:
                stream.write(json.dumps(dict(frame_id=frame,timestamp=100+frame*.1,
                    localization=dict(status='localized' if frame == 2 else 'unlocalized'),
                    latency_ms=100., frame_total_ms=200.))+'\n')
        db = sqlite3.connect(root/'live.sqlite3')
        db.executescript('''CREATE TABLE online_observations (
            observation_id TEXT,entity_id TEXT,session_id TEXT,frame_id TEXT,data TEXT);
            CREATE TABLE online_semantic_revisions (data TEXT);''')
        # History from the first period must never inflate this video's counts.
        db.execute('INSERT INTO online_observations VALUES (?,?,?,?,?)',
            ('history','old-entity','reference','0',json.dumps(dict(track_id='old-track',category='bench'))))
        for frame in ids:
            db.execute('INSERT INTO online_observations VALUES (?,?,?,?,?)',
                (f'obs-{frame}','current-entity',f'query-{name}',str(frame),
                 json.dumps(dict(track_id='track-1',category='unknown' if native else 'fire_extinguisher'))))
        if native:
            for frame in [0,3]:
                db.execute('INSERT INTO online_semantic_revisions VALUES (?)', (json.dumps(dict(
                    session_id=f'query-{name}',track_id='track-1',entity_id='current-entity',
                    description='A red extinguisher.',observed_at=100+frame*.1,available_at=102.,
                    evidence=dict(source_frame_id=frame,request_id='same-dam-batch',
                        grounding_latency_s=2.,description_generated_at=10000.))),))
        db.commit()
        db.close()
        return root

    def build(self):
        return reporter.build_report(self.folder,metadata_path=self.metadata,exporter_path=self.folder/'exporter.py')

    def test_partial_report_compares_only_published_common_inputs_and_exact_caption_sources(self):
        self.make_run('old', [0,1,2,3])
        self.make_run('new', [0,1,2],complete=False,frontier=1,native=True)
        result = self.build()
        self.assertFalse(result['complete'])
        self.assertEqual(result['matched_source_frame_count'],2)
        old, new = result['runs']['baseline'], result['runs']['native']
        self.assertEqual(old['all_evaluated']['evaluated_frames'],4)
        self.assertEqual(old['matched_inputs']['evaluated_frames'],2)
        self.assertEqual(old['database_matched_inputs']['observations'],2)
        self.assertEqual(new['database_all_evaluated']['described_tracks'],1)
        self.assertEqual(new['database_all_evaluated']['semantic_revisions'],1)
        self.assertEqual(new['database_all_evaluated']['observed_entities'],1)
        self.assertFalse(new['wall_s_is_final'])
        self.assertIn('不是定位准确率',result['definitions']['localization_gate_pass_fraction'])

    def test_complete_report_preserves_database_and_distinguishes_label_scope(self):
        old = self.make_run('old', [0,1,2,3])
        new = self.make_run('new', [0,1,2,3],native=True)
        before = {name: (path.stat().st_mtime_ns,path.read_bytes()) for name,path in
                  [('old',old/'live.sqlite3'),('new',new/'live.sqlite3')]}
        result = self.build()
        self.assertTrue(result['complete'])
        self.assertEqual(result['runs']['baseline']['database_all_evaluated']['described_tracks'],0)
        self.assertEqual(result['runs']['native']['database_all_evaluated']['semantic_revisions'],2)
        metrics = result['runs']['native']['database_all_evaluated']
        self.assertEqual(metrics['semantic_timeline_lag_mean_s'],metrics['semantic_return_delay_mean_s'])
        self.assertAlmostEqual(metrics['semantic_timeline_lag_mean_s'],1.85)
        self.assertEqual(metrics['dam_grounding_batches'],1)
        self.assertEqual(metrics['dam_grounding_batch_latency_mean_s'],2.)
        self.assertEqual(metrics['description_completed_wall_first_unix_s'],10000.)
        self.assertIn('不是模型推理耗时',result['definitions']['semantic_return_delay'])
        self.assertEqual(len(result['runs']['baseline']['prompted_categories']),8)
        self.assertIsNone(result['runs']['native']['prompted_categories'])
        self.assertEqual(result['input']['processing_resolution'],[640,360])
        self.assertAlmostEqual(result['input']['exported_average_fps'],10.)
        self.assertNotEqual(result['runs']['baseline']['tracking'],result['runs']['native']['tracking'])
        for name,path in [('old',old/'live.sqlite3'),('new',new/'live.sqlite3')]:
            self.assertEqual((path.stat().st_mtime_ns,path.read_bytes()),before[name])

    def test_unlocalized_streak_breaks_at_skipped_or_localized_frames(self):
        frames = [dict(frame_id=frame,timestamp=float(frame),localization=dict(status=status))
                  for frame,status in [(0,'unlocalized'),(1,'unlocalized'),(3,'unlocalized'),
                                       (4,'localized'),(5,'unlocalized')]]
        result = reporter.summarize_frames(frames)
        self.assertEqual(result['source_frame_gaps'],1)
        self.assertEqual(result['longest_consecutive_unlocalized']['duration_s'],1.)
        self.assertEqual(result['longest_consecutive_unlocalized']['frames'],2)
        self.assertEqual(result['localization_gate_pass_fraction'],.2)

    def test_incomplete_last_log_line_is_ignored_but_middle_corruption_is_rejected(self):
        root = self.make_run('old',[0,1])
        path = root/'frames.ndjson'
        with path.open('a') as stream:
            stream.write('{"frame_id":')
        frames,ignored = reporter.load_frames(path,1)
        self.assertEqual((len(frames),ignored),(2,1))
        path.write_text('{bad}\n')
        with self.assertRaises(json.JSONDecodeError):
            reporter.load_frames(path,1)


if __name__ == '__main__':
    unittest.main()
