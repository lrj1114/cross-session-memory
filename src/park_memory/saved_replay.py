"""Immutable, prepared timeline for the presentation UI.

Only the preparation worker ingests observations. HTTP reads select saved
checkpoints and deltas; seeking never touches a processing database or cursor.
"""
from bisect import bisect_right
from collections import OrderedDict
from copy import deepcopy
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import threading


def _pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode(), compresslevel=1)


def _unpack(value):
    return json.loads(gzip.decompress(value))


def _cell_key(cell):
    return cell.get('cell_key') or (','.join(map(str, cell['cell'])) if 'cell' in cell else json.dumps(cell.get('position', cell.get('center', cell)), sort_keys=True))


class SavedReplay:
    VERSION = 'saved-timeline-v2-safety'

    def __init__(self, controller, *, background=True):
        self.controller = controller
        self.folder = controller.folder
        digest = hashlib.sha256(self.VERSION.encode())
        for name in ('manifest.json', controller.manifest.get('seed_file', 'seed.ndjson'),
                     controller.manifest.get('replay_file', 'replay.ndjson'), 'overlay-boxes.ndjson'):
            path = self.folder / name
            if path.exists():
                digest.update(path.read_bytes())
        self.path = self.folder / ('saved-timeline-' + digest.hexdigest()[:20] + '.sqlite3')
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.checkpoints = OrderedDict()
        self._changes = None
        self.map_context = None
        self.progress = {'status': 'ready' if self.path.exists() else 'preparing', 'processed': len(controller.packets) if self.path.exists() else 0,
                         'total': len(controller.packets)}
        if not self.path.exists():
            if background:
                self.worker = threading.Thread(target=self.prepare, daemon=True, name='saved-timeline')
                self.worker.start()
            else:
                self.prepare()

    def status(self):
        return dict(self.progress)

    def prepare(self):
        from .online_server import ReplayController
        worker = None
        temporary = None
        try:
            with tempfile.TemporaryDirectory(prefix='saved-build-', dir=self.folder) as directory:
                root = Path(directory)
                for path in self.folder.iterdir():
                    if path.is_file() and (path.suffix in {'.json', '.ndjson'} or path.name == 'baseline.sqlite3'):
                        if path.name not in {'replay-cursor.json'}:
                            (root / path.name).symlink_to(path.resolve())
                worker = ReplayController(root)
                # This branch is exclusively owned by preparation, independent
                # of the legacy replay cursor and of live/raw-stream storage.
                worker.mission = 'safety'
                worker.reset()
                temporary = root / 'timeline.sqlite3'
                with sqlite3.connect(temporary) as db:
                    db.execute('CREATE TABLE frames (id INTEGER PRIMARY KEY, checkpoint INTEGER, data BLOB)')
                    db.execute('CREATE TABLE histories (id TEXT PRIMARY KEY, data BLOB)')
                    db.execute('INSERT INTO frames VALUES (0,1,?)', (_pack(worker.state()),))
                    for index, at in enumerate(worker.times, 1):
                        # Equal timestamps still get one saved record per packet.
                        deltas = worker._consume_until(index)
                        worker.time = at
                        state = worker.state() if index % 25 == 0 else worker.state(entity_ids={
                            a['entity_id'] for delta in deltas for a in delta.get('associations', [])})
                        if index % 25:
                            state['incremental'] = True
                            state['entity_updates'] = state.pop('entities')
                            state['entity_remove_ids'] = [link['alias_id'] for delta in deltas for link in delta.get('identity_links', [])]
                            state.pop('map_cells', None)
                            packet = worker.packets[index - 1]
                            cells = []
                            if packet.get('localization', {}).get('status') == 'localized':
                                keys = set()
                                for raw in packet.get('map_points', []):
                                    point = raw if isinstance(raw, dict) else {'position': raw}
                                    keys.add(','.join(str(math.floor(v / worker.memory.cell_size)) for v in point['position']))
                                for key in keys:
                                    row = worker.memory.db.execute('SELECT * FROM online_map_cells WHERE cell_key=?', (key,)).fetchone()
                                    if row:
                                        cells.append(dict(json.loads(row['data']), first_seen=row['first_seen'],
                                                          last_seen=row['last_seen'], sample_count=row['sample_count']))
                            state['map_updates'] = cells
                        db.execute('INSERT INTO frames VALUES (?,?,?)', (index, int(index % 25 == 0), _pack(state)))
                        self.progress = {'status': 'preparing', 'processed': index, 'total': len(worker.times)}
                    self.progress = {'status': 'preparing', 'phase': 'histories', 'processed': len(worker.times), 'total': len(worker.times)}
                    for eid in worker.memory._entities:
                        db.execute('INSERT INTO histories VALUES (?,?)', (eid, _pack(worker.history(eid))))
                    # An inspectable example is saved too; reads never query or
                    # mutate the preparation branch after publication.
                    db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, data BLOB)')
                    db.execute('INSERT INTO metadata VALUES (?,?)', ('example', _pack(worker.evidence_example())))
                worker.close()
                worker = None
                temporary.replace(self.path)
            self.progress = {'status': 'ready', 'processed': len(self.controller.times), 'total': len(self.controller.times)}
        except Exception as error:
            self.progress = {'status': 'failed', 'error': str(error), 'processed': self.progress['processed'],
                             'total': len(self.controller.times)}
        finally:
            if worker:
                worker.close()

    def _database(self):
        if not self.path.exists():
            raise ValueError('展示记录尚未准备完成，请稍后重试：' + self.progress['status'])
        return closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True))

    def state(self, at, *, copy=True):
        if not isinstance(at, (int, float)) or not math.isfinite(at):
            raise ValueError('time must be finite')
        at = max(0., min(float(at), self.controller.duration))
        index = bisect_right(self.controller.times, at)
        with self.lock:
            if index in self.cache:
                state = self.cache[index]
                self.cache.move_to_end(index)
            else:
                with self._database() as db:
                    start = index // 25 * 25
                    if start not in self.checkpoints:
                        row = db.execute('SELECT data FROM frames WHERE id=?', (start,)).fetchone()
                        self.checkpoints[start] = _unpack(row[0])
                        if len(self.checkpoints) > 6:
                            self.checkpoints.popitem(last=False)
                    self.checkpoints.move_to_end(start)
                    state = dict(self.checkpoints[start])
                    rows = db.execute('SELECT data FROM frames WHERE id>? AND id<=? ORDER BY id', (start, index))
                    entities = {e['entity_id']: e for e in state['entities']}
                    cells = {_cell_key(c): c for c in state['map_cells']}
                    for row in rows:
                        delta = _unpack(row[0])
                        for eid in delta.pop('entity_remove_ids', []):
                            entities.pop(eid, None)
                        for entity in delta.pop('entity_updates', []):
                            entities[entity['entity_id']] = entity
                        for cell in delta.pop('map_updates', []):
                            cells[_cell_key(cell)] = cell
                        delta.pop('incremental', None)
                        state.update(delta)
                    state['entities'] = list(entities.values())
                    state['map_cells'] = sorted(cells.values(), key=lambda c: (-c.get('last_seen', 0), ','.join(map(str, c.get('cell', [])))))[:12000]
                    state['map_preview_truncated'] = state['counts']['map_cells'] > len(state['map_cells'])
                self.cache[index] = state
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            result = deepcopy(state) if copy else dict(state)
            result['replay'] = {**result['replay'], 'time': at, 'mode': 'saved_readonly'}
            return result

    def _presentation(self, state):
        with self.lock:
            if self._changes is None:
                from .replay_changes import ReplayChanges
                self._changes = ReplayChanges(self.path, self.controller)
        state = self._changes.decorate(state)
        if self.map_context:
            camera = self.map_context.camera(state['replay']['time'])
            if camera:
                state['replay'].update(camera_context=camera, camera_position=camera['position'], frame_id=camera['frame_id'])
        return state

    def view(self, at, previous=None):
        state = self._presentation(self.state(at, copy=False))
        if previous is None:
            return state
        before = self._presentation(self.state(previous, copy=False))
        entities = {e['entity_id']: e for e in before['entities']}
        current = {e['entity_id']: e for e in state.pop('entities')}
        cells = {_cell_key(c): c for c in before['map_cells']}
        current_cells = {_cell_key(c): c for c in state.pop('map_cells')}
        state.update(incremental=True,
                     entity_updates=[e for key, e in current.items() if entities.get(key) != e],
                     entity_remove_ids=list(entities.keys() - current.keys()),
                     map_updates=[c for key, c in current_cells.items() if cells.get(key) != c],
                     map_remove_ids=list(cells.keys() - current_cells.keys()))
        return state

    def history(self, eid):
        if eid.startswith('observation-'):
            self._presentation(self.state(0, copy=False))
            return self._changes.history(eid)
        with self._database() as db:
            row = db.execute('SELECT data FROM histories WHERE id=?', (eid,)).fetchone()
        if not row:
            raise KeyError(eid)
        result = _unpack(row[0])
        result['history_scope'] = 'complete_saved_run'
        return result

    def example(self):
        with self._database() as db:
            return _unpack(db.execute("SELECT data FROM metadata WHERE key='example'").fetchone()[0])

    def evidence_resource(self, token):
        # Entire saved run is authorized in this retrospective presentation.
        return self.controller.evidence.get(token)
