"""Display independently rebuilt meshes in the jointly estimated metric coordinate frame."""
import argparse,json,hashlib,base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();guide=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');joint=a.root/'joint';validation=json.loads((joint/'validation.json').read_text());depth=json.loads((joint/'depth-validation.json').read_text());sids=['20260820_111857','20260827_151638'];fig=go.Figure();records=[];preview=[];colors=['#168d91','#dc8e39']
for k,sid in enumerate(sids):
 r=json.loads((joint/('geometry-'+sid)/'report.json').read_text());assert r['native_integrated_frames']==r['expected_steps'];assert next(x for x in depth if x['session_id']==sid)['passed']
 if k==0:assert next(x for x in validation['sessions'] if x['session_id']==sid)['passed']
 path=joint/('geometry-'+sid)/'native/backend/mesh.ply'
 with path.open() as f:
  for line in f:
   if line.startswith('element vertex '):nv=int(line.split()[-1])
   if line.startswith('element face '):nf=int(line.split()[-1])
   if line.strip()=='end_header':break
  V=np.loadtxt(f,max_rows=nv,usecols=range(6));F=np.loadtxt(f,max_rows=nf,usecols=(1,2,3),dtype=int)
 _,inv=np.unique(np.floor(V[:,:3]/.18).astype(int),axis=0,return_inverse=True);cnt=np.bincount(inv);W=np.column_stack([np.bincount(inv,weights=V[:,i])/cnt for i in range(6)]);G=inv[F];G=G[(G[:,0]!=G[:,1])&(G[:,0]!=G[:,2])&(G[:,1]!=G[:,2])];_,ix=np.unique(np.sort(G,axis=1),axis=0,return_index=True);G=G[np.sort(ix)];used,idx=np.unique(G,return_inverse=True);W=W[used];G=idx.reshape(-1,3)
 preview.append(W[:,:3].copy())
 fig.add_trace(go.Mesh3d(x=W[:,0],y=W[:,1],z=W[:,2],i=G[:,0],j=G[:,1],k=G[:,2],color=colors[k],opacity=.7,name=sid+' 实际重建表面',showlegend=True,hoverinfo='name',lighting=dict(ambient=.85,diffuse=.4,specular=0)))
 Q=np.loadtxt(joint/(sid+'-poses.txt')).reshape(-1,4,4)[::10,:3,3];fig.add_trace(go.Scatter3d(x=Q[:,0],y=Q[:,1],z=Q[:,2],mode='lines',line=dict(color=colors[k],width=5),name=sid+' 相机路线'))
 records.append({'session':sid,'frames':r['native_integrated_frames'],'native_mesh':str(path),'native_vertices':nv,'native_faces':nf,'display_vertices':len(W),'pose_sha256':hashlib.sha256(Path(r['pose_path']).read_bytes()).hexdigest(),'depth':next(x for x in depth if x['session_id']==sid)})
fig.update_layout(height=760,margin=dict(l=0,r=0,t=60,b=0),scene=dict(aspectmode='data',xaxis_title='X / 米',yaxis_title='Y / 米',zaxis_title='Z / 米',camera=dict(eye=dict(x=0,y=-.3,z=2.2))),updatemenus=[dict(type='buttons',direction='right',buttons=[dict(label='两期对照',method='update',args=[{'visible':[True]*4}]),dict(label='仅8月20日',method='update',args=[{'visible':[True,True,False,False]}]),dict(label='仅8月27日',method='update',args=[{'visible':[False,False,True,True]}]),dict(label='俯视',method='relayout',args=[{'scene.camera':dict(eye=dict(x=0,y=0,z=2.2),up=dict(x=0,y=1,z=0))}])])])
pf,axs=plt.subplots(1,3,figsize=(16,6))
for n,ax in enumerate(axs):
 for k,V in enumerate(preview):
  if n<2 and n!=k:continue
  ax.scatter(V[:,0],V[:,1],s=.12,c=colors[k],alpha=.55,rasterized=True)
 ax.set_aspect('equal');ax.set_xlabel('X / m');ax.set_ylabel('Y / m');ax.grid(alpha=.2);ax.set_title(['2026-08-20 11:18','2026-08-27 15:16','Same coordinate frame: both sessions'][n])
allxy=np.concatenate([V[:,:2] for V in preview]);lo=allxy.min(0)-3;hi=allxy.max(0)+3
for ax in axs:ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])
pf.tight_layout();png=joint/'common-geometry-top.png';pf.savefig(png,dpi=150);plt.close(pf)
preview_html='<section><h2>实际网格顶点俯视对照</h2><p>左：8月20日；中：8月27日；右：共同坐标叠加。来自重新融合的真实网格顶点；三维表面可在下方展开。</p><img style="width:100%" alt="两期实际重建网格的共同坐标俯视对照" src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'"></section>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>两期共同坐标几何对照</title><style>body{font:17px/1.7 system-ui;color:#173b45;margin:24px;background:#f4f7f7}section{background:white;border-radius:10px;padding:20px;margin:16px 0}.warn{background:#fff1d8;padding:16px}a{color:#087e82}</style><h1>8月20日＋8月27日：历史重建几何对照</h1><p class="warn"><b>版本说明：</b>本页是上一轮两期重建几何，供历史对照。本轮扩大日期连接和区域验证后，尚未通过整图验收；这里的旧验证数字不能作为当前可靠合图的结论。<a href="26期统一坐标检查.html">查看最新复查与原图证据</a></p><a href="26期统一坐标检查.html">返回26期统一坐标检查</a><p>青色：8月20日11:18；橙色：8月27日15:16。各期按联合优化后的位姿重新融合全部RGB-D帧，再在同一坐标系中显示。</p><p class="warn">这是两期共同坐标几何对照，尚未将重叠三角面融合成单一表面，也不代表26期合图完成。原有实体坐标没有移植到此图。</p><section><b>怎么看：</b>切换日期看同一段道路和建筑表面是否重合；拖动旋转、滚轮放大。相机走的路线可以不同，不需要让两条轨迹处处重合。颜色区分日期，不是语义分类。</section>'''+preview_html+'<details><summary>展开交互三维表面（浏览器需支持WebGL）</summary>'+fig.to_html(full_html=False,include_plotlyjs=True)+'</details>'+'''<section><b>验证依据：</b>8月20日的59个留出对应，覆盖约137米；联合优化留出位置残差中位0.161米、最大0.294米，旋转最大约1.7°。两期局部原始深度一致性检查通过。该结果依赖估计参考和视觉匹配，未完成独立测绘精度验收，不能把0.294米说成真实最大定位误差。</section>'''
page+='<section>'+''.join(f"<p>{r['session']}：完整融合 {r['frames']:,} 帧；原网格 {r['native_vertices']:,} 顶点，网页简化显示 {r['display_vertices']:,} 顶点。</p>" for r in records)+'<p>显示简化分辨率0.18米；原生融合体素0.2米。几何简化只为浏览。</p></section>'
page+='<script>document.querySelector("details").addEventListener("toggle",function(){if(this.open){const p=this.querySelector(".js-plotly-plot");if(p&&window.Plotly)Plotly.Plots.resize(p)}})</script>'
(guide/'两期共同坐标几何.html').write_text(page);(joint/'shared-geometry-manifest.json').write_text(json.dumps({'sessions':records,'same_metric_coordinate_frame':True,'single_fused_surface':False,'all26_complete':False,'absolute_accuracy_verified':False},indent=2));print('Published',len(records))
