"""Static, self-contained atlas index + lazy evidence files from exact source versions."""
from pathlib import Path
from collections import defaultdict
import json,io,base64,shutil,sqlite3
from PIL import Image
from .store import Store


def link_evidence(guide, name, source):
    target=Path(guide)/name
    if target.is_symlink() and target.resolve()!=source.resolve():target.unlink()
    if not target.exists():target.symlink_to(source.resolve())


def publish(output,guide=None):
    output=Path(output);media=output/'media';media.mkdir(exist_ok=True)
    db=Store(output/'memory.sqlite3');sessions=db.rows('sessions');entities=db.rows('entities');obs=db.rows('observations');events=db.rows('events');changes=db.rows('changes');reg=db.rows('registration')
    m=json.loads((output/'manifest.json').read_text());patterns=json.loads((output/'patterns.json').read_text())
    reviews=[dict(zip(['target_id','verdict','reviewer','evidence','recorded_at'],r)) for r in db.db.execute('SELECT target_id,verdict,reviewer,evidence,recorded_at FROM reviews ORDER BY id')]
    retention={r[0]:r[1] for r in db.db.execute('SELECT observation_id,tier FROM retention')};db.close()
    byentity=defaultdict(list)
    for r in obs:byentity[r['entity_id']].append(r)
    failed=[]
    for n,r in enumerate(obs):
        name='park-memory-'+r['id']+'.json';dest=media/name
        if not dest.exists():
            payload={'observation_id':r['id'],'frame':r['representative_frame'],'time':r['representative_time'],'source':r['rgb_path'],'image':None,'crop':None}
            for key,path,size in [('image',r['rgb_path'],(800,450)),('crop',r['crop_path'],(240,240))]:
                if path and Path(path).is_file():
                    try:
                        im=Image.open(path).convert('RGB');im.thumbnail(size);buf=io.BytesIO();im.save(buf,format='JPEG',quality=75);payload[key]='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
                    except (OSError,ValueError) as ex:failed.append({'id':r['id'],'error':str(ex)})
            dest.write_text(json.dumps(payload,ensure_ascii=False))
        if guide:
            link_evidence(guide,name,dest)
        r['media']=name;r['tier']=retention[r['id']]
        r.pop('samples',None) # exact per-frame times remain in SQLite, lazy detail JSON below.
        if n%1000==0:print('Evidence media',n,len(obs),flush=True)
    details=output/'history';details.mkdir(exist_ok=True)
    for e in entities:
        from .query import history
        name='park-memory-'+e['id']+'.json';file=details/name;file.write_text(json.dumps(history(output/'memory.sqlite3',e['id']),ensure_ascii=False))
        if guide:
            link_evidence(guide,name,file)
        e['history_file']=name
    from .trajectory import prepare_trajectories
    prepare_trajectories(sessions,output,guide)
    revisions_file=output/"trajectory-revisions.json"
    revisions=json.loads(revisions_file.read_text()) if revisions_file.exists() else {}
    for session in sessions:
        if session["id"] not in revisions:continue
        revision=revisions[session["id"]]
        session["trajectory"]["revision"]=revision
        if not revision.get("dataset"):continue
        report=json.loads((Path(revision["geometry"])/"report.json").read_text())
        if report["native_integrated_frames"]!=report["expected_steps"]:raise ValueError("Incomplete revised geometry")
        revised={**session,"id":session["id"]+"-geometry-revision","dataset":revision["dataset"],"mapping":revision["geometry"]}
        prepare_trajectories([revised],output/"geometry-revisions",guide)
        revised["id"]=session["id"];revised["frames"]=report["native_integrated_frames"]
        revised["first"]=revised["trajectory"]["samples"][0]["time"]
        revised["last"]=revised["trajectory"]["samples"][-1]["time"]
        revised["coordinate_frame"]=session["coordinate_frame"]+"@geometry-"+revised["trajectory"]["pose_sha256"][:10]
        revised["geometry_candidate"]=True;revised["geometry_url"]=revision["geometry_url"]
        revised["trajectory"]["version"]=revision["label"]
        revised["trajectory"]["status"]="新几何候选；全程精度与语义尚待验收"
        session["latest_geometry"]=revised
    payload={'manifest':{k:v for k,v in m.items() if k not in ['source','policy']},'sessions':sessions,'entities':entities,'observations':obs,
             'events':events,'changes':changes,'registration':reg,'patterns':patterns,'reviews':reviews}
    (output/'atlas-data.json').write_text(json.dumps(payload,ensure_ascii=False))
    template=Path(__file__).with_name('atlas.html').read_text();page=template.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    file=output/'园区实体与事件记忆.html';file.write_text(page)
    if guide:
        target=Path(guide)/file.name
        if target.is_symlink():target.unlink()
        elif target.exists():shutil.copy2(target,output/'previous-atlas.html');target.unlink()
        target.symlink_to(file.resolve())
    (output/'publication.json').write_text(json.dumps({'media':len(obs),'histories':len(entities),'media_failures':failed,'html_bytes':file.stat().st_size},indent=2))
    print('Published',file,flush=True)
