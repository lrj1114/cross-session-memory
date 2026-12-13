"""Date-aware semantic retrieval over aligned DAAAM submaps."""
import json,re,time,os
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
import numpy as np
from daaam.utils.embedding import CLIPHandler,SentenceEmbeddingHandler,get_combined_embedding
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
def select_sessions(question,sessions,scope='auto'):
 names=[s['session_id'] for s in sessions];latest=names[-1]
 if scope in names:return [scope]
 if scope=='all':return names
 if scope=='history':return names[:-1]
 if scope=='latest':return [latest]
 if scope!='auto':raise ValueError('未知时期选择')
 dates=[]
 for s in sessions:
  date=s['capture_date'];y,m,d=date.split('-')
  if any(token in question for token in [date,date.replace('-',''),f'{int(m)}月{int(d)}日',f'{int(m)}月{int(d)}号',f'{int(m)}/{int(d)}']):dates.append(s['session_id'])
 if dates:
  if len(dates)==1 and any(w in question for w in ['之前','以前','之后','以后']):
   pivot=dates[0];before=any(w in question for w in ['之前','以前']);dates=[n for n in names if (n<pivot if before else n>pivot)]
   if not dates:raise ValueError('该时间范围没有已加载录制')
  elif len(dates)>1 and any(w in question for w in ['到','之间','至']):dates=[n for n in names if min(dates)<=n<=max(dates)]
  if any(w in question for w in ['和现在','与现在','和当前','与当前','和最新','与最新']) and latest not in dates:dates.append(latest)
  return dates
 explicit=re.findall(r'(?:20\d{2}[-年/])?(\d{1,2})[月/\-](\d{1,2})(?:日|号)?',question)
 if explicit:raise ValueError('该日期尚未加载，当前可用日期：'+', '.join(s['capture_date'] for s in sessions))
 if any(w in question for w in ['昨天','前天','今天','今日']):
  delta=2 if '前天' in question else 1 if '昨天' in question else 0;day=(datetime.now(ZoneInfo('Asia/Shanghai'))-timedelta(days=delta)).date().isoformat();matches=[s['session_id'] for s in sessions if s['capture_date']==day]
  if matches:return matches
  raise ValueError('没有该日录制；最新已录制日期是'+sessions[-1]['capture_date']+'，不是实时画面。可改问“最新录制中……”')
 if any(w in question for w in ['对比','比较','变化','变了','历史和现在','以前和现在','过去和现在']):return names
 if any(w in question for w in ['上次','上一期']):return names[-2:-1]
 if any(w in question for w in ['历史','以前','过去','之前']):return names[:-1]
 return [latest]
class TemporalSceneQuery:
 def __init__(self,index_root=None):
  self.index_root=Path(index_root) if index_root else ROOT/'temporal-index'
  self.feature_report=json.loads((self.index_root/'report.json').read_text())
  self.sentence_handler=None
  if self.feature_report.get('combined_dimension'):
   self.sentence_handler=SentenceEmbeddingHandler(model_name='/home/jialianzheng/daaam-runtime/models/sentence-t5-xl',device=os.environ.get('DAAAM_RETRIEVAL_DEVICE','cuda:2'))
  self.rows=json.loads((self.index_root/'records.json').read_text());self.sessions=json.loads((self.index_root/'sessions.json').read_text());self.embeddings=np.load(self.index_root/'embeddings.npy');self.handler=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device=os.environ.get('DAAAM_RETRIEVAL_DEVICE','cuda:2'));self.row_sessions=np.array([x['session_id'] for x in self.rows]);self.description_terms=[set(re.findall(r'[a-z]+',x['description'].lower())) for x in self.rows]
  # Optional date-qualified, auditable naming overlay; never overwrite source graphs.
  naming_path=self.index_root/'region-names.json'
  if naming_path.exists():
   proposals=json.loads(naming_path.read_text())['regions']
   names={(p['session_id'],p['region_id']):p for p in proposals}
   for session in self.sessions:
    for region in session['regions']:
     proposal=names.get((session['session_id'],region['region_id']))
     if proposal:
      for key in ['candidate_name','name_status','official_name','visual_evidence','boundary_status','naming_method','frames']:
       region[key]=proposal[key]
 def answer(self,question,search_text=None,scope='auto',top_k=3):
  start=time.monotonic();selected=select_sessions(question,self.sessions,scope);text=search_text or question;vector=self.handler.extract_text_features([text])[0]
  if self.sentence_handler is not None:
   sentence=self.sentence_handler.extract_text_embeddings([text],show_progress=False)[0];vector=get_combined_embedding(vector,sentence,.5,.5)
  if self.embeddings.shape[1]!=len(vector):raise ValueError('Embedding dimension mismatch')
  cos=self.embeddings@vector;stop={'a','an','the','where','is','are','of','with','in','on','there','find','me','please','what','was','were','when','last','latest','previous','recording'};terms=set(re.findall(r'[a-z]+',text.lower()))-stop;lex=np.array([len(terms&t)/max(1,len(terms)) for t in self.description_terms]);quality=np.array([0 if r["layer"]=="OBJECTS" else .04 if r.get("position_supported",False) else .2 for r in self.rows]);score=.8*cos+.2*lex-quality;out=[]
  for session in selected:
   indices=np.flatnonzero(self.row_sessions==session);best=indices[np.argsort(-score[indices])[:top_k]]
   for i in best:
    row=dict(self.rows[i]);row['semantic_score']=float(cos[i]);row['hybrid_rank_score']=float(score[i]);out.append(row)
  return dict(query=text,candidates=out,selected_sessions=selected,elapsed_s=time.monotonic()-start,date_scope=[s['capture_date'] for s in self.sessions if s['session_id'] in selected],latest_recorded_date=self.sessions[-1]['capture_date'],coordinate_frame='8月27日参考地图，单位米；采用估计外参、地面先验和跨次刚性配准',retrieval_mode='image_clip_sentence_combined' if self.sentence_handler else 'description_clip_baseline',index_root=str(self.index_root),caveat='各期观测保留；跨期身份关联仍待验证。部分描述来自恢复掩码重试，尚未人工确认。最新录制不代表今天现场。')
