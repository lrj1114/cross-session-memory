from pathlib import Path
import json,numpy as np
B=Path('/home/jialianzheng/daaam-runtime');O=B/'dynamic-continuity-20261112';V=B/'visual-review-20261111';G=B/'multi-session-20261031/technical-guide';d=B/'private-dynamics-20261107'
r=json.loads((O/'continuity.json').read_text());samples={x['frame']:x for x in json.loads((d/'motion-evidence600/report.json').read_text())['samples']}
for row in r['frames']:
 i=row['frame'];sel=r['selected'].get(str(i))
 if sel:
  mask=np.fromfile(d/'motion-evidence600'/f"{samples[i]['timestamp_ns']}.bin",dtype=np.uint8).reshape(360,640);x1,y1,x2,y2=np.array(sel['box']).astype(int);roi=mask[max(0,y1):min(360,y2),max(0,x1):min(640,x2)];sel['motion_gate_pixels_in_box']=int(np.count_nonzero(roi))
(O/'continuity.json').write_text(json.dumps(r,indent=2))
p=json.loads((V/'dynamic-inline.json').read_text());backup=O/'previous-inline.json'
if not backup.exists():backup.write_text(json.dumps(p,ensure_ascii=False))
else:p=json.loads(backup.read_text())
by={x['frame']:x for x in r['frames']}
for f in p['payload']['frames']:
 f['person_detections']=by[f['frame']]['detections'];f['person_track']=r['selected'].get(str(f['frame']))
p['payload']['person_tracker']='Local Grounding DINO tiny every frame + bidirectional LK association, reviewed seed frame146';p['payload']['person_identity_verified']=False
js=p['script'];start=js.index('const DYNAMIC_DATA=')+len('const DYNAMIC_DATA=');end=js.index(';(()=>',start);js=js[:start]+json.dumps(p['payload'],ensure_ascii=False).replace('<','\\u003c')+js[end:]
js=js.replace("c.drawImage(imageCache[k],0,0,640,360);if(r)","c.drawImage(imageCache[k],0,0,640,360);for(const a of f.person_detections){const b=a.box;c.strokeStyle='#a7adb5';c.lineWidth=1;c.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1])}if(f.person_track){const b=f.person_track.box;c.strokeStyle='#15dd91';c.lineWidth=3;c.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);c.fillStyle='#074c35';c.fillRect(b[0],Math.max(0,b[1]-22),170,22);c.fillStyle='white';c.font='14px sans-serif';c.fillText('人物 A · 二维接续候选',b[0]+3,Math.max(16,b[1]-5))}if(r)")
js=js.replace("r?'保存的位置投影 · 待核验':'此帧没有保存位置记录，不补造跟踪点'","f.person_track?(r?'绿框：二维接续；红十字：原生三维记录':'绿框：二维接续；此帧无原生三维记录'):'灰框：检测到的人；尚未接续为人物 A'")
js=js.replace("'原始片段 '+d.frames[0].seconds.toFixed(2)+'～'+d.frames.at(-1).seconds.toFixed(2)+'秒；真实保存11次位置，分布在146～161帧。'","'本片段81帧；二维接续59帧（132～190），原生三维11次（146～161）。当前：人员检测 '+f.person_detections.length+' 个；'+(f.person_track?'人物 A 接续成功（候选）；框内运动门槛通过像素 '+f.person_track.motion_gate_pixels_in_box:'人物 A 身份未接续，不能据此说人不存在。')")
js=js.replace("d.frames.findIndex(f=>f.frame===161):d.frames.length-1","d.frames.findIndex(f=>f.frame===190):d.frames.length-1").replace("slider.value=d.frames.findIndex(f=>f.frame===146)","slider.value=d.frames.findIndex(f=>f.frame===132)")
p['script']=js
p['markup']=p['markup'].replace('播放有轨迹记录的短段','播放人物二维接续段').replace('播放完整原始片段','从头播放：含未接续帧').replace('value="36"','value="0"')
a=p['markup'].index('<p class="note">');p['markup']=p['markup'][:a]+'''<p class="note"><b>本次实际新增：逐帧人员检测＋二维身份接续。</b>绿框是从已核对第146帧向前、向后自动接续的人物 A 候选；灰框是其他人员检测，未确认属于谁。第132～190帧接续59帧，开头110～131帧仍未接上。红十字和右图保留原来的11次三维记录，没有把二维框伪装成新增三维动态结果。仅在本81帧片段测试；不是完整视频验收。</p><p>为什么以前只标中间：原生输出要求深度、运动证据、点簇形成和轨迹保存同时通过；人物检测不要求这些条件。当前框内运动像素是诊断信息，不能单独定位某一帧具体在哪个内部步骤被拒绝。多人交叉或遮挡时仍可能断轨；身份不确定时显示灰框。</p></div>'''
invpath=O/'inventory.json'
if invpath.exists():
 inv=json.loads(invpath.read_text());count=sum(x['candidates'] for x in inv);nonzero=sum(x['candidates']>0 for x in inv)
 p['markup']+=f'<details><summary>只有这一个样本吗？查看26期当前地图的动态结果清单</summary><p>当前26期地图有{nonzero}期保存了动态候选，共{count}条。0条仅表示该版本未保存，不代表录像无人运动。另有8月14日专项修正版整期2条候选，属于另一个版本，不重复相加。此前逐帧核对过的是人物 A 的11次三维记录；其余不是已经验收的成功样本。</p><table><tr><th>录制</th><th>已保存候选轨迹</th><th>核验状态</th></tr>'
 for v in inv:p['markup']+=f"<tr><td>{v['session']}</td><td>{v['candidates']}</td><td>仅盘点原生记录，未做完整人物身份验收</td></tr>"
 p['markup']+='</table></details>'
p['payload']['inventory']=json.loads(invpath.read_text()) if invpath.exists() else []
(V/'dynamic-inline.json').write_text(json.dumps(p,ensure_ascii=False))
css='body{font:17px/1.7 system-ui;color:#20384a;background:#f4f6f3;max-width:1300px;margin:25px auto;padding:0 18px}.columns{display:grid;grid-template-columns:1.3fr 1fr;gap:20px}.card{background:white;border-radius:10px;padding:18px}.buttons{display:flex;gap:10px;margin:18px 0}button{font:inherit;padding:9px;cursor:pointer}input{width:100%}.note{background:#fff0d8;padding:15px}td,th{padding:6px 20px;border-bottom:1px solid #ddd}@media(max-width:800px){.columns{grid-template-columns:1fr}}'
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>人物二维接续与原生三维动态对照</title><style>'+css+'</style><h1>先看有没有跟住同一个人，再看三维位置</h1>'+p['markup']+'<script>'+js+'</script></html>'
for folder in [V,G,O]:(folder/'动态跟踪直观演示.html').write_text(page)
print('Published 59 real per-frame detections; original 11 native positions retained. Zero motion mask:',sum(x['motion_gate_pixels_in_box']==0 for x in r['selected'].values()))
