"""Publish visually reviewed descriptive proposals, retaining region IDs and source geometry.
These labels describe the sampled views; they are not surveyed names or semantic-boundary ground truth.
"""
import json,html,hashlib,base64,io
from pathlib import Path
import numpy as np
import spark_dsg as sd
from PIL import Image,ImageDraw,ImageFont
B=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
O=Path('/home/jialianzheng/daaam-runtime/improvements-20261102/region-naming')
G=B/'technical-guide'; session='20260914_111154'
labels=[
 ('入口与相邻林荫道路（混合区域）','玻璃旋转门、门外铺地与林荫道路同时出现。该聚类跨越室内外，不能视为单独大厅。','mixed_indoor_outdoor'),
 ('楼旁道路与车辆停放区','林荫道路、楼边摩托车/电动车、汽车和黄色网格标线。','outdoor_road_parking'),
 ('低层玻璃门建筑旁的开阔路面','低层建筑的玻璃门窗、蓝色横条、周围开阔铺装路面及草地边缘。','outdoor_building_frontage'),
 ('楼体与草地之间的道路（有大巴观测）','道路一侧是楼体，另一侧是草地；样本画面中可见大巴。车辆是观测状态，不是区域永久属性。','outdoor_road'),
 ('楼旁停车路段与路口','楼边停放车辆、草地边缘、道路箭头和黄色网格标线。','outdoor_road_parking'),
 ('停车场及出入口周边','成排汽车、停车标志、道闸/入口设施及带棚停车区域。','outdoor_parking_entrance'),
 ('林荫步行道路与楼旁绿化区','树木、绿篱、铺装道路、长椅及楼体外立面；样本中有骑行者。','outdoor_tree_lined_path')]
selection=json.loads((O/'view-selection.json').read_text());source=B/'semantics'/session/'clustered_dsg_with_summaries.json';graph=sd.DynamicSceneGraph.load(str(source));rooms={str(r.id):r for r in graph.get_layer('ROOMS').nodes};places={n.id.value:n for n in graph.get_layer('TRAVERSABILITY').nodes}
entries=[]
for row,(name,observation,scene) in zip(selection,labels):
 assert row['region_id']==f'R({len(entries)})'
 entry=dict(**row,candidate_name=name,scene_type_candidate=scene,name_status='visual_proposal_not_human_verified',official_name=None,visual_evidence=observation,naming_method='Codex visual inspection of three spatially associated RGB frames; not automated DAM or human ground truth',boundary_status='mixed_indoor_outdoor_requires_split_review' if len(entries)==0 else 'not_validated',view_selection='15/50/85 percentiles of temporally ordered camera frames with nearest region place within 3m XY; representative sample only',source_graph=str(source))
 room=rooms[row['region_id']];meta=dict(room.attributes.metadata.get());meta.update({k:entry[k] for k in ['candidate_name','scene_type_candidate','name_status','official_name','visual_evidence','naming_method','boundary_status']});meta['name_evidence_frames']=row['frames'];room.attributes.metadata.set(meta);room.attributes.name=name
 for cid in room.children():
  p=places[int(cid)];m=dict(p.attributes.metadata.get());m.update(parent_region_id=row['region_id'],parent_region_candidate_name=name,parent_region_name_status=entry['name_status']);p.attributes.metadata.set(m)
 entries.append(entry)
graph.save(str(O/'20260914-named-proposals.dsg.json'))
(O/'region-names.json').write_text(json.dumps(dict(schema_version=1,scope='20260914 only; other sessions unmodified',regions=entries),ensure_ascii=False,indent=2))
original=sd.DynamicSceneGraph.load(str(source));reload=sd.DynamicSceneGraph.load(str(O/'20260914-named-proposals.dsg.json'))
for layer in ['TRAVERSABILITY','ROOMS','BUILDINGS','OBJECTS','BACKGROUND_OBJECTS']:
 a={n.id.value:np.asarray(n.attributes.position) for n in original.get_layer(layer).nodes};b={n.id.value:np.asarray(n.attributes.position) for n in reload.get_layer(layer).nodes};assert a.keys()==b.keys();assert all(np.array_equal(a[k],b[k]) for k in a)
assert all(n.attributes.name for n in reload.get_layer('ROOMS').nodes)
(O/'validation.json').write_text(json.dumps(dict(named_regions=7,inherited_place_labels=2193,total_places=len(places),unassigned_places=83,ids_positions_unchanged=True,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),official_names_claimed=0,gpu_inference_launched=False),indent=2))
parts=['<!doctype html><meta charset="utf-8"><title>七区候选命名与画面核对</title><style>body{font:17px sans-serif;max-width:1250px;margin:30px auto;line-height:1.7}section{border-top:1px solid #ddd;padding:18px 0}figure{display:inline-block;width:31%;margin:1%}img{width:100%}.note{color:#8a4c00}</style><h1>9月14日：七区候选名称与画面证据</h1><p>来源：原三期主图中的9月14日记录。名称是对采样画面的描述性提议，尚未人工验收，不是正式楼名或房间名。R编号不变。其他日期尚未按同样方式命名。可点击图片查看原帧。</p><p class="note">R(0)同时覆盖室内入口和室外道路，表明分区边界也有问题；补名称不能修复分区。相机位置采用估计轨迹，视野可能看到区域外物体。三帧不保证覆盖整个区域。</p>']
md=['# 七区候选名称与原始画面核对\n','这次修复的是区域可读名称缺失。空间位置节点本来就不需要各自有房间名；区域名、区域边界及正式地名是三个不同问题。\n','现有脚本明确禁止推断用途，且从未写入区域原生name。此次保留原图，单独导出带名称提议的图，接入查询界面。候选名称来自Codex查看真实RGB，不是本地Qwen识图结果，也未人工验收。\n','| 区域 | 候选名称 | 原始帧号（从0开始） |\n|---|---|---|']
for e in entries:
 parts.append(f'<section><h2>{e["region_id"]}：{html.escape(e["candidate_name"])}</h2><p>{html.escape(e["visual_evidence"])} 地点节点数：{e["num_places"]}。状态：候选名称，待人工核对。</p>')
 for i,d in zip(e['frames'],e['distances_m']):
  url=f'/frame?session={session}&index={i}'
  thumbnail=Image.open(B/'datasets'/session/'rgb'/f'{i:06d}.png').convert('RGB');thumbnail.thumbnail((640,360));buf=io.BytesIO();thumbnail.save(buf,format='JPEG',quality=85);embedded='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
  parts.append(f'<figure><a href="{url}"><img loading="lazy" src="{embedded}"></a><figcaption>帧{i}；相机至最近地点XY距离{d:.2f}米</figcaption></figure>')
 parts.append('</section>');md.append(f'| {e["region_id"]} | {e["candidate_name"]} | '+', '.join(map(str,e['frames']))+' |')
md+=['\nR(0)样本横跨室内入口、室外道路和门外，已明确标为混合区域。这说明现有自动聚类不等于真实房间划分，不能把名称补上就宣称完成语义分区。要进一步修好，需用更多关键帧的场景/门口转换证据约束聚类，并验收边界。\n','其余六区目前是画面所支持的宽泛描述，边界仍未验收；R(3)/R(4)可能是同一条道路的分段。正式建筑名、功能和房间号仍需清晰标牌、可靠平面图或现场人员确认，不能编造。\n','下一步自动化：按区域采多视角→视觉模型输出场景类型与证据帧→剔除手/衣服等偶然对象→检查室内外及入口转换→必要时拆分区域→生成候选名→人工确认。此次完成七区候选命名与查询接入，没有宣称已实现上述全部自动化或修好分区边界。\n','[在线逐区画面核对](http://127.0.0.1:8766/guide/区域命名与画面核对.html)；[原始名称与证据JSON](../../improvements-20261102/region-naming/region-names.json)。\n','本次只读取已有RGB并处理图元数据，未启动本地模型推理或全段重建，没有新增GPU显存测量；常驻服务显存不归入本任务。']
sheet=Image.new('RGB',(1440,7*360+100),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',26);small=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
draw.text((20,15),'9月14日七区候选名称与原始画面对照（未人工验收）',font=font,fill='#26394b')
for j,e in enumerate(entries):
 y=80+j*360;draw.text((20,y),e['region_id']+'：'+e['candidate_name'],font=font,fill='#26394b')
 for k,(i,d) in enumerate(zip(e['frames'],e['distances_m'])):
  im=Image.open(B/'datasets'/session/'rgb'/f'{i:06d}.png').convert('RGB');im.thumbnail((460,259));sheet.paste(im,(20+k*475,y+45));draw.text((20+k*475,y+307),f'帧{i}；最近地点XY距离{d:.2f}米',font=small,fill='#26394b')
sheet.save(G/'七区名称与画面对照.png')
md.insert(3,'无需下载HTML：在VS Code中打开本文，按 **Ctrl+Shift+V** 即可直接看下图；论文式展示图下方也附有七区的21张画面。在线HTML走SSH隧道直接打开即可，缩略图已内嵌；下载HTML仅是可选的离线查看方式。\n\n![七区候选名称与21张原始画面对照](七区名称与画面对照.png)\n')
(G/'区域命名与画面核对.html').write_text('\n'.join(parts));(G/'区域命名与画面核对.md').write_text('\n'.join(md))
print(json.dumps(dict(regions=7,output=str(O)),ensure_ascii=False))
