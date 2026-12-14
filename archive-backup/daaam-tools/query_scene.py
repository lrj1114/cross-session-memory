"""Reusable local semantic retrieval and evidence-based map queries (no remapping)."""
import argparse
import json
import time
import re
from pathlib import Path
import numpy as np
import spark_dsg as sdsg
from scipy.spatial import cKDTree
from daaam.utils.embedding import CLIPHandler

ROOT=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030')

class SceneQuery:
    def __init__(self, graph_path=None,device='cuda:2'):
        self.graph=sdsg.DynamicSceneGraph.load(str(graph_path or ROOT/'semantics/hierarchical_dsg.json'))
        self.handler=CLIPHandler(model_name='ViT-B-16',device=device,
            pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt')
        features=self.graph.metadata.get()['features']
        description_text=json.loads((ROOT/'semantics/descriptions.json').read_text())
        self.rows=[];vectors=[]
        rooms={}
        places=self.graph.get_layer('TRAVERSABILITY')
        for room in self.graph.get_layer('ROOMS').nodes:
            for child in room.children():rooms[child]=str(room.id)
        self.region_positions=[]
        for n in places.nodes:
            if n.id.value in rooms:
                self.region_positions.append((np.array(n.attributes.position),rooms[n.id.value]))
        region_tree=cKDTree([v[0] for v in self.region_positions]) if self.region_positions else None
        for name in ['OBJECTS','BACKGROUND_OBJECTS']:
            if not self.graph.has_layer(name):continue
            for n in self.graph.get_layer(name).nodes:
                m=n.attributes.metadata.get()
                d=str(description_text.get(str(n.attributes.semantic_label)) or m.get('description') or '')
                f=features.get(str(n.attributes.semantic_label),{}).get('clip_feature')
                if not f or d.strip().lower() in ('','unknown') or sum(c.isalpha() for c in d)<8:continue
                temporal=m.get('temporal_history',{})
                self.rows.append(dict(id=str(n.id),node_id=n.id.value,semantic_id=int(n.attributes.semantic_label),
                    layer=name,position_m=np.asarray(n.attributes.position).tolist(),description=d,
                    first_observed_unix_s=temporal.get('first_observed'),last_observed_unix_s=temporal.get('last_observed')))
                if region_tree:
                    distance,index=region_tree.query(n.attributes.position)
                    self.rows[-1]['nearest_semantic_region']=self.region_positions[int(index)][1] if distance<=5 else None
                    self.rows[-1]['distance_to_region_place_m']=float(distance)
                vectors.append(f)
        self.embeddings=np.asarray(vectors,dtype=np.float32)
        self.embeddings/=np.maximum(np.linalg.norm(self.embeddings,axis=1,keepdims=True),1e-10)

    def search(self,text,top_k=5,near=None):
        started=time.monotonic()
        query=self.handler.extract_text_features([text])[0]
        scores=self.embeddings@query
        stop={'a','an','the','where','is','are','of','with','in','on','there','find','me','please','what'}
        terms=set(re.findall(r'[a-z]+',text.lower()))-stop
        lexical=np.asarray([sum(t in re.findall(r'[a-z]+',o['description'].lower()) for t in terms)/max(1,len(terms)) for o in self.rows])
        rank_scores=.8*scores+.2*lexical
        indices=np.argsort(-rank_scores)[:min(top_k,len(scores))]
        result=[]
        for i in indices:
            row=dict(self.rows[i]);row['semantic_score']=float(scores[i])
            row['hybrid_rank_score']=float(rank_scores[i])
            if near is not None:row['distance_to_query_m']=float(np.linalg.norm(np.asarray(row['position_m'])-near))
            result.append(row)
        return dict(query=text,candidates=result,elapsed_s=time.monotonic()-started,
            caveat='Candidates are model-described fragments; positions/identity/region boundaries are unverified.')

    def answer(self,question,search_text=None,top_k=5):
        evidence=self.search(search_text or question,top_k)
        top=evidence['candidates'][0] if evidence['candidates'] else None
        answer=('未找到可检索的对象描述。' if top is None else
            f"最相近的候选为 {top['id']}，地图坐标（米）为 {np.round(top['position_m'],2).tolist()}。描述：{top['description']}。这是模型候选，尚未人工确认。")
        return dict(question=question,answer=answer,answer_mode='deterministic evidence readout, not LLM reasoning',**evidence)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('question',nargs='?')
    p.add_argument('--search-text',help='English retrieval text; current CLIP encoder is English-oriented')
    p.add_argument('--device',default='cuda:2')
    p.add_argument('--output',type=Path)
    p.add_argument('--smoke-test',action='store_true')
    args=p.parse_args()
    engine=SceneQuery(device=args.device)
    if args.smoke_test:
        result=[]
        for query,words in [('glass door',('door','glass')),('flowerpot',('pot','planter')),('palm tree',('palm','tree'))]:
            r=engine.answer(query,top_k=5)
            assert any(any(w in c['description'].lower() for w in words) for c in r['candidates']),query
            for c in r['candidates']:
                assert engine.graph.has_node(c['node_id'])
                assert np.allclose(engine.graph.get_node(c['node_id']).attributes.position,c['position_m'])
            result.append(r)
    else:
        if not args.question:p.error('question required')
        result=engine.answer(args.question,args.search_text)
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(text)
    print(text)

if __name__=='__main__':main()
