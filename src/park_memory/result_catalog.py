"""Read-only summary of separately versioned results in the unified workspace."""
from copy import deepcopy
from pathlib import Path
import json
import sqlite3
import time


class ResultCatalog:
    def __init__(self, comparison, episodes):
        self.comparison, self.episodes = comparison, episodes
        self.cached = None
        self.cached_at = 0

    def summary(self):
        if self.cached is not None and time.monotonic()-self.cached_at < 30:
            return deepcopy(self.cached)
        status = self.comparison.status()
        current = self.comparison.state(status['duration'])['runs'].get('new', {})
        with self.episodes.lock:
            self.episodes._load()
            source = Path(self.episodes.database)
            with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True) as db:
                entities = db.execute('SELECT COUNT(*) FROM entities').fetchone()[0]
            historical = dict(sessions=len(self.episodes.sessions), entities=entities,
                observations=len(self.episodes.observations),
                ordinary_observations=sum(not e['id'].startswith('transition-') for e in self.episodes.events),
                change_candidates=sum(e['id'].startswith('transition-') for e in self.episodes.events),
                database=str(source))
        guide = self.episodes.runtime/'multi-session-20261031/technical-guide'
        total_map = {}
        path = guide/'unified-safety-data.json'
        if path.is_file():
            data = json.loads(path.read_text())
            total_map = dict(counts=data['meta']['counts'], source_database=data['meta'].get('source_registry'),
                coordinate_frame=data['meta']['coordinate_frame'], native_dam_merged=False)
            merge = data.get('merge', {})
            selected_merge = next((r for r in merge.get('runs', []) if r['threshold'] == merge.get('default_threshold')), None)
            if selected_merge:
                total_map['merge'] = dict(version=merge['version'], threshold=selected_merge['threshold'],
                    radius_m=merge['radius_m'], feature_observations=merge['feature_observations'],
                    **selected_merge['stats'])
            if merge.get('quality'):
                total_map['quality'] = merge['quality']
        new = status.get('runs', {}).get('new', {})
        metrics = new.get('metrics', {})
        geometry = self.comparison.geometry_revision or {}
        report = geometry.get('report', {})
        experiment_path = Path(getattr(self.comparison, 'folder', '.'))/'cumulative25-20261117/report.json'
        experiment = json.loads(experiment_path.read_text()) if experiment_path.is_file() else {}
        self.cached = dict(updated='2026-11-17', read_only=True,
            integration_scope='unified_navigation_and_provenance; databases_remain_separate',
            native_dam=dict(session_id=status.get('session_id'), run_id=new.get('run_id'),
                processed_frames=new.get('processed_frames'), total_frames=status.get('total_frames'),
                duration_s=status.get('duration'), source_fps=metrics.get('fps'),
                wall_s=metrics.get('wall_s'), original_localized_frames=metrics.get('localized_frames'),
                semantic_revisions=new.get('semantic_revisions'),
                usable_records=current.get('counts', {}).get('entities'),
                groups=len(current.get('entity_groups', [])),
                quality_excluded=current.get('focus_policy', {}).get('hidden_reasons', {}).get('entities', {}).get('invalid_visual_evidence',0)),
            geometry=dict(method=report.get('method'), valid_frames=report.get('valid_frames'),
                total_frames=report.get('total_frames'), missing_frames=len(report.get('missing_frames', [])),
                future_frames_used=bool(geometry.get('future_frames_used')),
                independent_ground_truth_used=report.get('independent_ground_truth_used',False)),
            historical=historical, total_map=total_map,
            cumulative_update={k:experiment.get(k) for k in ('status','processed_frames','visible_outcomes','baseline_entities_reused','map_cells_added','sources_unchanged')},
            boundaries=[
                '新版 DAM 完整运行目前只有第26期；26期归档来自历史 DAAAM 结果。',
                '已增加前25期底库接第26期保存DAM输入的实际记忆更新测试；它使用冻结离线坐标，区别于原先只用第一期的原始图像验证分支。在线表面格子不是完整TSDF增量扩张。',
                '园区总图对象层仍为历史安全子集，尚未合入新版 DAM 实体。',
                '归档几何修正和候选组使用后续信息，属于事后分析。',
                '跨期关联和器材组仍待核实；当前没有已确认物理变化的验收结论。',
                '未训练专门的记忆管理模型；写入、关联与保留由规则及数据库事务控制。'])
        self.cached_at=time.monotonic()
        return deepcopy(self.cached)
