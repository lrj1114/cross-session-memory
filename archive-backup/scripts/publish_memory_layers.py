"""Publish the L0–L3 ledger into the existing fixed local site."""
import argparse
import json
import sqlite3
from pathlib import Path
from park_memory.layers import MemoryLayers


def publish(database, guide):
    database, guide = Path(database), Path(guide)
    m = MemoryLayers(database)
    try:
        states = m.records('state')
        sources = {s['id']:s for s in m.records('source')}
        episodes = m.records('episode')
        maps = m.records('map')
        report = json.loads(database.with_suffix('.layers.json').read_text())
        entities = {}
        for r in states:
            e=entities.setdefault(r['subject'],{'id':r['subject'],'category':r['value']['category'],'revisions':[]})
            e['revisions'].append(r)
        ordered=sorted(entities.values(),key=lambda e:(-len({sources[r['source_ids'][0]]['subject'] for r in e['revisions']}),e['id']))
        payload={'report':report,'entities':ordered,'sources':sources,'episodes':episodes,'maps':maps}
        text=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
        template=Path(__file__).with_name('memory_layers.html').read_text()
        target=guide/'前四层记忆.html'
        target.write_text(template.replace('__MEMORY_PAYLOAD__',text))
        (guide/'前四层记忆核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        index=guide/'index.html'
        if index.exists():
            page=index.read_text()
            if '["layers",' not in page and 'const primary=' not in page:
                if 'const pages=[' not in page:
                    raise ValueError('fixed entry navigation format changed')
                page=page.replace('const pages=[','const pages=[["layers", "前四层记忆 L0–L3", "前四层记忆.html"],',1)
                index.write_text(page)
        return target
    finally:m.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,required=True);p.add_argument('--guide',type=Path,required=True)
    a=p.parse_args();print(publish(a.db,a.guide))
