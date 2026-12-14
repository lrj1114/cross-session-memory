from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
B=Path('/home/jialianzheng');R=B/'daaam-runtime/pose-repair-20261111';G=B/'daaam-runtime/multi-session-20261031/technical-guide';font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
for sid,j in json.loads((R/'repair-plan.json').read_text()).items():
 old=B/'daaam-runtime/all-sessions-20261106'/sid/'droid-dataset';new=Path(j['dataset']);P=np.loadtxt(old/'pose/poses.txt').reshape(-1,4,4);Q=np.loadtxt(new/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((old/'timestamps.json').read_text()));i=int(np.argmax(np.linalg.norm(np.diff(P[:,:3,3],axis=0),axis=1)/np.diff(ts)));k=i+1
 K=np.array(json.loads((old/'camera_info.json').read_text())['intrinsics']);a=np.array(Image.open(old/'rgb'/f'{i:06d}.png').convert('RGB'));b=np.array(Image.open(old/'rgb'/f'{k:06d}.png').convert('RGB'));d=np.load(old/'depth'/f'{i:06d}.npy');h,w=d.shape
 v,u=np.mgrid[:h,:w];good=np.isfinite(d)&(d>.3)&(d<8);z=d[good];xyz=np.c_[(u[good]-K[0,2])*z/K[0,0],(v[good]-K[1,2])*z/K[1,1],z];rgb=a[good]
 def warp(T):
  X=xyz@T[:3,:3].T+T[:3,3];valid=X[:,2]>.2;X=X[valid];color=rgb[valid];uv=np.rint(X[:,:2]/X[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int);ok=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);uv=uv[ok];X=X[ok];color=color[ok];order=np.argsort(-X[:,2]);overlay=b.copy();overlay[uv[order,1],uv[order,0]]=(.5*b[uv[order,1],uv[order,0]]+.5*color[order]).astype(np.uint8);return overlay,len(uv)
 x,n=warp(np.linalg.inv(P[k])@P[i]);y,m=warp(np.linalg.inv(Q[k])@Q[i]);panels=[(a,f'原始RGB：第{i}帧'),(b,f'原始RGB：第{k}帧'),(x,f'旧位姿投影叠加：{n}点落入画面'),(y,f'修复位姿投影叠加：{m}点落入画面')];canvas=Image.new('RGB',(2*w,2*(h+42)+95),'white');draw=ImageDraw.Draw(canvas)
 for idx,(im,label) in enumerate(panels):
  xx=(idx%2)*w;yy=(idx//2)*(h+42);draw.text((xx+12,yy+5),label,font=font,fill='#20384a');canvas.paste(Image.fromarray(im),(xx,yy+42))
 draw.text((12,2*(h+42)+8),sid+'  最严重跳变相邻帧；仅投影有效深度，未测到的区域不补画。',font=font,fill='#20384a');draw.text((12,2*(h+42)+40),'投影点数和局部重合用于检查一致性，不代表测量真值；人物运动会造成局部重影。',font=font,fill='#79520d');name='位姿修复-'+sid+'-原帧投影.png';canvas.save(G/name);canvas.save(R/sid/'raw-projection-comparison.png');print(sid,i,k,n,m,flush=True)
