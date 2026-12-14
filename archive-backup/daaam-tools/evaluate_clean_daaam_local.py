"""Seq0 original-NaVQA reconstruction local-model comparison, NOT paper Table1 score.
Uses official SceneUnderstandingAgent/tools, original question scoring helpers,
local protocol adapter only. No references are included in LLM requests.
"""
import argparse,importlib.util,json,os,sys,time,traceback,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--graph',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=30);p.add_argument('--functional-smoke',action='store_true');p.add_argument('--only-ids',default='');a=p.parse_args()
r=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104'); src=r/'ros-ws/src/daaam'
spec=importlib.util.spec_from_file_location('official_eval_navqa',src/'scripts/eval_navqa.py');ev=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ev;spec.loader.exec_module(ev)
from daaam.utils.embedding import CLIPHandler,SentenceEmbeddingHandler
from daaam.scene_understanding.services import SceneUnderstandingAgent
from daaam.scene_understanding.config import SceneUnderstandingConfig
from daaam.utils.evaluation import preprocess_scene_graph,START_TIMES
from local_responses_bridge import LocalResponsesBridge
import spark_dsg as sdsg
os.environ.setdefault('OPENAI_API_KEY','local-placeholder-not-an-api-key')
graph=Path(a.graph);sg=sdsg.DynamicSceneGraph.load(str(graph));prov=ev.read_provenance(sg,graph)
clip=CLIPHandler(model_name=prov.clip.model_name,backend=prov.clip.backend,pretrained=prov.clip.pretrained,device='cuda')
sentence=SentenceEmbeddingHandler(model_name=prov.sentence.model_name,device='cuda')
sg=preprocess_scene_graph(sg,START_TIMES[0],graph.parent/'background_objects.yaml')
config=SceneUnderstandingConfig(model_name='Qwen3-4B-Q4_K_M',max_iterations=8,available_tools=list(ev.AVAILABLE_TOOLS))
config.tool_config.clip_model_name=prov.clip.model_name;config.tool_config.clip_backend=prov.clip.backend;config.tool_config.sentence_embedding_model_name=prov.sentence.model_name
agent=SceneUnderstandingAgent(config,clip_handler=clip,sentence_handler=sentence);bridge=LocalResponsesBridge();agent.client=bridge
samples=json.loads(Path('/home/jialianzheng/daaam-runtime/navqa-table1-20261103/questions-public-reconstructed/questions-0.json').read_text())['data'][:a.limit]
if a.only_ids:
 wanted=set(a.only_ids.split(','));samples=[s for s in samples if s['id'] in wanted]
 if {s['id'] for s in samples}!=wanted:raise ValueError('Unknown retry question ID')
if a.functional_smoke:
 samples=[{'id':'manual-smoke-door','type':'text','length_category':'SMOKE','question':'Describe a door observed during the first 30 seconds. Retrieve evidence from the scene graph; if no door is supported, say so.','answers':{},'end_time':START_TIMES[0]+30}]
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);rows=[]
def plain(x):
 if hasattr(x,'model_dump'):return x.model_dump(mode='json')
 if hasattr(x,'__dict__'):return {k:plain(v) for k,v in vars(x).items()}
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [plain(v) for v in x]
 return x
for sample in samples:
 started=time.monotonic();startcall=len(bridge.calls);row={'id':sample['id'],'type':sample['type'],'length_category':sample['length_category'],'question':sample['question'],'ground_truth':sample['answers'],'status':'failed'}
 try:
  qsg=sg.clone();end=sample['end_time']-START_TIMES[0]
  row['filter_removed']=ev.filter_scene_graph_by_time(qsg,0.0,end)
  agent.update_scene_graph(qsg)
  prediction,history,messages=agent.answer_query(ev.RESPONSE_TYPES[sample['type']],sample['question'])
  row.update(status='answered',prediction=prediction.model_dump(),errors={} if a.functional_smoke else ev.evaluate_output(sample,prediction),history=plain(history),messages=plain(messages))
 except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
 row.update(wall_seconds=time.monotonic()-started,llm_calls=bridge.calls[startcall:]);rows.append(row)
 result={'protocol':'manual short-graph tool-loop functional smoke' if a.functional_smoke else 'original NaVQA seq0 public 3-second references reconstruction, local contrast','paper_table1_equivalent':False,'graph':str(graph),'model':bridge.model,'seed':0,'questions_attempted':len(rows),'questions_answered':sum(x['status']=='answered' for x in rows),'rows':rows,'limitations':['Only seq0; one seed; local quantized4B vs GPT-5-mini','References reconstructed, not authors filled original files; text answers require human grading','Full offline graph filtered to question end; not a strict causal streaming-memory test','No original reference answers are sent to model']}
 metrics={}
 for category in ['ALL','SHORT','MEDIUM','LONG']:
  group=[x for x in rows if category=='ALL' or x['length_category']==category];entry={'attempted':len(group),'answered':sum(x['status']=='answered' for x in group)}
  binary=[x for x in group if x['type']=='binary'];entry['binary_questions']=len(binary)
  if binary:entry['binary_accuracy_failures_count_wrong']=sum(x.get('errors',{}).get('binary_iscorrect',0) for x in binary)/len(binary)
  for label,keys in [('position_error_m',['position_error']),('temporal_error_min',['time_error','duration_error'])]:
   values=[float(x['errors'][k]) for x in group for k in keys if k in x.get('errors',{}) and math.isfinite(float(x['errors'][k]))];entry[label+'_valid_answers']=len(values)
   if values:entry[label+'_mean_on_valid_answers']=sum(values)/len(values)
  metrics[category]=entry
 result['metrics']=metrics
 temp=out.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2));temp.replace(out)
 print(sample['id'],row['status'],round(row['wall_seconds'],2),flush=True)
print('Local comparison complete',flush=True)
