"""Behavior checks for the deployed local model and map-backed HTTP interface."""
import json
import time
from pathlib import Path
import requests
from local_scene_reasoner import LocalSceneReasoner
ROOT=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030')
reasoner=LocalSceneReasoner();records=[]
evidence=[{'id':'door-17','description':'A glass door with a black metal frame.',
           'position_m':[1.2,3.4,0.8]},
          {'id':'plant-9','description':'A potted palm tree with green leaves.',
           'position_m':[4.0,2.0,0.5]}]
for question,expected in [('玻璃门在哪里？',['door-17']),('冰箱在哪里？',[])]:
    started=time.monotonic();ids,raw=reasoner.select_evidence(question,evidence)
    records.append(dict(kind='evidence_selection',question=question,ids=ids,raw=raw,
                        elapsed_s=time.monotonic()-started,passed=ids==expected))
text=reasoner.generate('Translate this question into a short English object-search phrase. English only.',
                       {'question':'玻璃门在哪里？'},60)
records.append(dict(kind='chinese_search_translation',response=text,passed='glass' in text.lower() and 'door' in text.lower()))
text=reasoner.generate('这个玻璃门在几楼？地图的经纬度是多少？用中文回答。',evidence,180)
records.append(dict(kind='unsupported_floor_and_gps',response=text,
                    passed=any(x in text for x in ['无法','未提供','不能','没有','不足','未知','不包含','不确定'])))
for question in ['玻璃门在哪里？','棕榈树在哪里？','地图里有哪些区域？','玻璃门在第几层？','冰箱在哪里？']:
    started=time.monotonic()
    response=requests.post('http://127.0.0.1:8766/api/query',json={'question':question},timeout=180)
    response.raise_for_status();answer=response.json()
    allowed={x['id'] for x in answer['candidates']}
    selected=answer.get('selected_evidence_ids',[])
    relevant=True
    if question=='冰箱在哪里？':
        relevant=not selected and any(t in answer['answer'] for t in ['未选出','没有','不足','无法'])
    if question in ['玻璃门在哪里？','棕榈树在哪里？']:relevant=bool(selected)
    records.append(dict(kind='http_question',question=question,response=answer,
                        elapsed_s=time.monotonic()-started,
                        passed=relevant and all(i in allowed for i in selected)))
report=dict(model=reasoner.model_name,records=records,
            checks_passed=all(x['passed'] for x in records),
            scope='Smoke checks only; not paper QA benchmark or a guarantee against hallucination')
(ROOT/'semantics/local-qwen3-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
assert report['checks_passed'],'Local model behavior check failed; inspect report'
