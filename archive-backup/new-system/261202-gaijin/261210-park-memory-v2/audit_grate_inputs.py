"""Replay the known painted numeral and true drain grate through the v2 live gate."""
import json

import numpy as np

from grate_review import review_views
from ledger import COLD, LEGACY


def main():
    session = '20260813_152548'
    release = LEGACY / 'snapshot-quality/grate-release' / f'{session}.json'
    old = json.loads(release.read_text())['grate_review']
    poses = np.loadtxt(COLD / session / 'pose/poses.txt').reshape(-1,4,4)
    cases = {'entity:20260813_152548:dsg:5692549928996307075':'painted_number',
             'entity:20260813_152548:dsg:5692549928996306955':'physical_grate'}
    results = {}
    for eid, name in cases.items():
        views = [{'frame':row['frame'], 'image_path':row['path'], 'bbox_2d':row['box'],
                  'box_source':row['box_source'], 'camera_position_m':poses[row['frame'],:3,3].tolist()}
                 for row in old[eid]['views']]
        results[name] = {'baseline_verdict':old[eid]['verdict'], 'v2':review_views(session,views)}
    print(json.dumps(results,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
