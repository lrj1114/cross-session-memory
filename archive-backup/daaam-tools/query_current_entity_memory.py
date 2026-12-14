"""Read-only entity history query. IDs are candidate identities, not verified physical identities."""
import sqlite3,json,argparse
from pathlib import Path
DATABASE=Path('/home/jialianzheng/daaam-runtime/entity-memory-20261112/memory.sqlite3')
def history(entity_id,as_of=None):
 con=sqlite3.connect('file:'+str(DATABASE)+'?mode=ro',uri=True)
 try:
  row=con.execute('SELECT payload FROM entities WHERE entity_id=?',(entity_id,)).fetchone()
  if row is None:return None
  entity=json.loads(row[0]);observations=[json.loads(r[0]) for r in con.execute('SELECT payload FROM observations WHERE entity_id=? ORDER BY session_id,observation_id',(entity_id,))];observations=[r for r in observations if as_of is None or r['session_id']<=as_of];visible={r['id'] for r in observations};associations=[json.loads(r[0]) for r in con.execute('SELECT payload FROM associations WHERE source_id IN (SELECT observation_id FROM observations WHERE entity_id=?) AND target_id IN (SELECT observation_id FROM observations WHERE entity_id=?)',(entity_id,entity_id))];associations=[r for r in associations if r.get('source_id') in visible and r.get('target_id') in visible]
  # Do not expose future observations via the entity metadata in an as-of query.
  entity={**entity,'observation_ids':[r['id'] for r in observations],'sessions':[r['session_id'] for r in observations],'association_pair_ids':[r['id'] for r in associations]};entity['native_decisions']=[r for r in entity.get('native_decisions',[]) if r['observation_id'] in visible];entity['status']='cross_session_candidate' if len(observations)>1 else 'single_observation_candidate' if observations else 'not_yet_observed';entity['native_track_id']=entity.get('native_track_id') if observations else None;entity['first_observed_session']=observations[0]['session_id'] if observations else None;entity['last_observed_session']=observations[-1]['session_id'] if observations else None
  return {'entity':entity,'observations':observations,'associations':associations,'as_of':as_of,'missing_observation_means_disappearance':False,'proposal_generation_is_offline':True}
 finally:con.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('entity_id');p.add_argument('--as-of');a=p.parse_args();print(json.dumps(history(a.entity_id,a.as_of),ensure_ascii=False,indent=2))
