from pathlib import Path
import json
from plotly.offline import get_plotlyjs
B=Path('/home/jialianzheng');R=B/'daaam-runtime/visual-review-20261111';G=B/'daaam-runtime/multi-session-20261031/technical-guide';template=(B/'daaam-tools/explainable_map_template.html').read_text().replace('__PLOTLY__',get_plotlyjs());versions=json.loads((B/'daaam-runtime/pose-repair-20261111/current-versions.json').read_text());plan=json.loads((B/'daaam-runtime/pose-repair-20261111/repair-plan.json').read_text())
for sid in versions:
 payload=json.loads((R/sid/'map-evidence.json').read_text());page=template.replace('__SESSION__',sid).replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'));(R/sid/'地图与语义.html').write_text(page);(G/('全期地图-'+sid+'.html')).write_text(page)
 if sid in plan:(G/('全期地图-'+sid+'-位姿修复后.html')).write_text(page)
print('Refreshed 26 layered viewers with CPU 2D view and optional real 3D')
