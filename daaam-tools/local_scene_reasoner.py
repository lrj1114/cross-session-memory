"""Local Qwen3 inference through a loopback llama.cpp service.

Map facts are retrieved separately. This is not the paper's GPT agent benchmark.
"""
import json
import os
import re
import time
import requests
from pathlib import Path

MODEL_PATH=Path('/home/jialianzheng/daaam-runtime/models/Qwen3-4B-GGUF')
ENDPOINT=os.environ.get('DAAAM_LOCAL_LLM_URL','http://127.0.0.1:8767')

class LocalSceneReasoner:
    def __init__(self, device=None):
        if not (MODEL_PATH/'download-verification.json').exists():
            raise RuntimeError('Qwen3 weights are not yet downloaded and SHA256 verified')
        response=requests.get(ENDPOINT+'/health',timeout=3)
        response.raise_for_status()
        self.endpoint=ENDPOINT
        self.model_name='Qwen3-4B-Q4_K_M'
        self.last_metrics={}

    def generate(self, instruction, evidence, max_new_tokens=256):
        system=('Answer only from the provided map evidence. Object descriptions are model '
            'predictions and may be wrong. Never invent coordinates, rooms, counts, floors, '
            'geographic location or unseen objects. If evidence is insufficient, say so. '
            'Candidate fragments are not necessarily distinct physical objects. /no_think')
        messages=[{'role':'system','content':system},{'role':'user','content':instruction+
                  '\nMAP EVIDENCE:\n'+json.dumps(evidence,ensure_ascii=False)}]
        started=time.monotonic()
        response=requests.post(self.endpoint+'/v1/chat/completions',json={
            'model':self.model_name,'messages':messages,'max_tokens':max_new_tokens,
            'temperature':0,'chat_template_kwargs':{'enable_thinking':False}},timeout=120)
        response.raise_for_status();payload=response.json()
        self.last_metrics={'elapsed_s':time.monotonic()-started,'usage':payload.get('usage',{}),
                           'timings':payload.get('timings',{})}
        return payload['choices'][0]['message']['content'].strip()

    def select_evidence(self, question, evidence, limit=3):
        """Accept only existing IDs; numeric facts are always read from the map."""
        raw=self.generate('Evaluate whether the descriptions actually support this question: '+question+
            '\nRetrieved candidates can ALL be irrelevant. Never select a record merely because it was retrieved. '
            'First check what objects its description actually depicts. Select at most '+str(limit)+' matching records. '
            'Return ONLY JSON, reason before IDs: {"supported": true, "reason": "brief evidence-based reason", "ids": ["existing ID"]}. '
            'If no description supports the requested object or relation, return {"supported": false, "reason": "not described", "ids": []}. '
            'Do not guess based on similar colors, shape, or coordinates.',evidence,320)
        try:
            match=re.search(r'\{[\s\S]*\}',raw)
            parsed=json.loads(match.group())
            if parsed.get('supported') is not True:return [],raw
            ids=parsed['ids'];allowed={o['id'] for o in evidence}
            if not isinstance(ids,list) or any(i not in allowed for i in ids):raise ValueError('unknown ID')
            return list(dict.fromkeys(ids))[:limit],raw
        except (ValueError,TypeError,AttributeError,KeyError):return [],raw

    def explain_evidence(self,question,evidence):
        """Generate a short cited explanation, retaining the source text beside it."""
        raw=self.generate('原问题：'+question+
            '\n请用中文概括这些已选候选的可见外观，帮助用户辨认，并引用原始 id。'
            '坐标和区域会由程序另行显示，不要复述或推断坐标、距离、楼层、区域编号、建筑名或物体总数。'
            '不要回答位置问题，只做忠实外观概括。简短作答，不超过三句话。',
            [{'id':o['id'],'description':o['description']} for o in evidence],300)
        if not any(o['id'] in raw for o in evidence):
            if not evidence:return '没有可用的源对象描述。'
            source=evidence[0]
            translated=self.generate('仅将这条 description 忠实翻译成中文，不新增信息。',
                                     {'description':source['description']},240)
            return source['id']+'（源描述翻译）：'+translated
        return raw

if __name__=='__main__':
    m=LocalSceneReasoner()
    print(m.generate('玻璃门在哪里？请引用对象编号。',[
        {'id':'object-17','position_m':[1.2,3.4,0.8],
         'description':'a glass door with a black frame'}]),flush=True)
