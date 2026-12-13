"""Bounded, read-only inspection of the exact configured replay database."""
from contextlib import closing
import json
import math


class MemoryStorage:
    def __init__(self, comparison):
        self.comparison = comparison

    def entity(self, run, entity_id, offset=0, limit=20):
        offset, limit = int(offset), int(limit)
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError('invalid raw observation page')
        with self.comparison.lock:
            self.comparison._refresh()
            if run not in self.comparison.archives:
                raise KeyError(run)
            archive = self.comparison.archives[run]
            canonical = archive.canonical(entity_id)
            identifiers = [eid for eid in archive.entity_rows if archive.canonical(eid) == canonical]
            if not identifiers:
                raise KeyError(entity_id)
            marks = ','.join('?' for _ in identifiers)
            params = [*identifiers, archive.session]
            with closing(archive._connect()) as db:
                db.execute('BEGIN')
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                row = db.execute('SELECT data FROM online_entities WHERE entity_id=?', (canonical,)).fetchone()
                entity = json.loads(row[0]) if row else None
                clause = 'entity_id IN ('+marks+') AND session_id=?'
                total = db.execute('SELECT COUNT(*) FROM online_observations WHERE '+clause, params).fetchone()[0]
                observations = [dict(observation_id=r['observation_id'], data=json.loads(r['data']),
                    association=json.loads(r['association'])) for r in db.execute(
                    'SELECT observation_id,data,association FROM online_observations WHERE '+clause+
                    ' ORDER BY timestamp,observation_id LIMIT ? OFFSET ?', [*params, limit, offset])]
                events = [json.loads(r[0]) for r in db.execute('SELECT data FROM online_events WHERE entity_id IN ('+marks+') ORDER BY rowid', identifiers)]
                revisions = [json.loads(r[0]) for r in db.execute('SELECT data FROM online_semantic_revisions WHERE entity_id IN ('+marks+') ORDER BY rowid', identifiers)] if 'online_semantic_revisions' in tables else []
                # Return actual nearby cell rows without scanning the whole map.
                meta = dict(db.execute('SELECT key,value FROM online_meta')) if 'online_meta' in tables else {}
                size = float(meta.get('map_cell_size_m', .25))
                position = (entity or {}).get('position') or (entity or {}).get('reported_position')
                cells = []
                if 'online_map_cells' in tables and position and size > 0:
                    center = [math.floor(v/size) for v in position]
                    keys = [','.join(map(str, (center[0]+x, center[1]+y, center[2]+z)))
                        for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1)]
                    for r in db.execute('SELECT * FROM online_map_cells WHERE cell_key IN ('+','.join('?' for _ in keys)+')', keys):
                        cells.append({**dict(r), 'data':json.loads(r['data'])})
                schema = {table:[dict(r) for r in db.execute('PRAGMA table_info('+table+')')]
                    for table in ('online_entities','online_observations','online_semantic_revisions','online_events','online_map_cells') if table in tables}
            return dict(read_only=True, source_database=str(archive.database.resolve()),
                storage_format='SQLite; data/payload columns contain JSON text',
                run_id=archive.run_id, session_id=archive.session, requested_entity_id=entity_id,
                canonical_entity_id=canonical, raw_entity=entity, raw_observations=observations,
                entity_groups=[g for g in archive.groups() if canonical in g['member_entity_ids']] if archive.inspection_focus else [],
                group_database=str(archive.folder/'entity-groups.sqlite3') if archive.inspection_focus else None,
                observations_total=total, offset=offset, limit=limit,
                next_offset=offset+len(observations) if offset+len(observations)<total else None,
                raw_semantic_revisions=revisions, raw_events=events,
                map_storage=dict(coordinate_frame=meta.get('coordinate_frame'), cell_size_m=size,
                    nearby_saved_cells=cells, geometry_revision=self.comparison.config.get('geometry_revision'),
                    note='online_map_cells 是轻量观测表面；26期共同三角网格为外部 PLY，网页 JSON 为展示导出，坐标系不可混用。'),
                schema=schema,
                field_notes=dict(entity_id='跟踪/关联记录编号，不等于已核验实物身份',
                    position='内部地图坐标（米）；null 表示无可靠位置',
                    reported_position='保存的测量值，仍需结合定位与身份状态核对',
                    timestamp='原图采集 Unix 秒；网页按北京时间显示',
                    available_at='该信息可供记忆使用的时间',
                    candidate='待核实；不是已确认事件',
                    observation_count='帧测量数量，不是物体数量'))
