"""Publish a map viewer from existing geometry and annotations."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from plotly.offline import get_plotlyjs


FIRST_SESSION = '20260813_152548'
RUNTIME = Path(__file__).resolve().parents[1] / 'daaam-runtime'
GUIDE = RUNTIME / 'multi-session-20261031' / 'technical-guide'
TEMPLATE = Path(__file__).with_name('explainable_map_template.html')


def write_page(path, page):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(page)
            stream.flush()
            temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def publish_map(payload, guide_dir, *, archive_path=None, aliases=()):
    meta = payload['meta']
    session = meta['session_id']
    guide_dir.mkdir(parents=True, exist_ok=True)
    if session == FIRST_SESSION:
        from first_session_safety import apply_first_session_safety
        from map_region_anchors import apply_region_anchors

        apply_region_anchors(payload)
        apply_first_session_safety(
            payload,
            dsg_path=Path(meta['map_root']) / 'dsg.json',
            dataset=Path(meta['dataset']),
            guide_dir=guide_dir,
        )

    json_data = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    page = TEMPLATE.read_text(encoding='utf-8').replace('__PLOTLY__', get_plotlyjs()).replace(
        '__DATA__', json_data
    ).replace('__SESSION__', session)
    path = guide_dir / f'全期地图-{session}.html'
    for alternate in (archive_path, *aliases):
        if alternate is not None:
            write_page(alternate, page)
    write_page(path, page)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default=FIRST_SESSION)
    parser.add_argument('--guide', type=Path, default=GUIDE)
    args = parser.parse_args()
    source = RUNTIME / 'visual-review-20261111' / args.session / 'map-evidence.json'
    payload = json.loads(source.read_text(encoding='utf-8'))
    if payload['meta']['session_id'] != args.session:
        raise ValueError('Map evidence does not match the requested recording')
    path = publish_map(payload, args.guide)
    print(f'{path}: {len(payload["objects"])} objects, {len(payload["regions"])} regions')


if __name__ == '__main__':
    main()
