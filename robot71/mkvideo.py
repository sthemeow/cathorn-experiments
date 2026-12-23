"""python mkvideo.py METHOD TITLE -> left/right/third/sync mp4. 2 steps per second, every step is one real frame."""
import json,sys,cv2,numpy as np,subprocess,imageio_ffmpeg,third,shutil
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cam import *
M,title=sys.argv[1:3];J=json.load(open(f'video/{M}.json'));OBJ=dict(beaker2='小烧杯',conical_bottle01='小锥形瓶',conical_bottle02='中锥形瓶',graduated_cylinder_03='量筒')
ft={s:ImageFont.truetype('t/font.ttc',s) for s in(20,24,28)}
def text(im,items):
 p=Image.fromarray(im[:,:,::-1]);d=ImageDraw.Draw(p)
 for x,y,s,c,t in items:d.text((x,y),t,font=ft[s],fill=c)
 return np.array(p)[:,:,::-1].copy()
def bar(im,j,name):
 """caption strip under the untouched picture"""
 w=im.shape[1];b=np.full((64,w,3),(32,20,14),'uint8');o=OBJ[j['scene']['target']]
 a=f"{name}  起点 {j['scene']['id'][3:]} · {o}   第 {j['k']+1} 步"
 c=f"离{'估计' if j['blind'] else ''}抓取点 {j['dist']:.0f} mm   "+('最后一段：不再看图，直接走到估计位置'+(f"   最终误差 {j['err']:.2f} mm" if j.get('last') else '') if j['blind'] else f"当步估计误差 {j['err']:.2f} mm" if j['err'] is not None else '目标贴边，沿用上一次估计')
 return np.vstack([im,text(b,[(16,4,24,(240,245,250),a),(16,35,20,(255,190,110) if j['blind'] else (150,215,205),c)])])
paths={}
for j in J:paths.setdefault(j['scene']['id'],[]).append(j)
def frame(j):
 s=j['scene'];src=j['src'] or j['out']
 for e in 'LR':
  if j['src'] and not Path(j['out']+e+'.png').exists():shutil.copyfile(src+e+'.png',j['out']+e+'.png')
 L,R=[cv2.imread(j['out']+e+'.png') for e in 'LR'];T=cv2.imread(j['out']+'T.png')
 seq=paths[s['id']];uv=third.proj([q['P'] for q in seq],s);k=j['k'];pt=lambda v:tuple(np.rint(v*8).astype(int).tolist())
 for i in range(k):cv2.line(T,pt(uv[i]),pt(uv[i+1]),(60,140,255) if not seq[i+1]['blind'] else (60,220,255),2,cv2.LINE_AA,3)
 P=np.array(j['P']);ax=rot(j['pry']);a=third.proj([P+ax[:,2]*18,P+ax[:,2]*110],s);cv2.arrowedLine(T,pt(a[0]),pt(a[1]),(255,120,30),2,cv2.LINE_AA,3,.25)
 dn=third.proj([P,np.r_[P[:2],773]],s)
 for t in np.linspace(.05,1,14)[:-1:2]:cv2.line(T,pt(dn[0]+(dn[1]-dn[0])*t),pt(dn[0]+(dn[1]-dn[0])*(t+.06)),(235,235,235),1,cv2.LINE_AA,3)
 ti=third.proj([s['xy'][0]+[785+est_h[s['target']]]],s)[0];T=text(T,[(int(ti[0])-14*len(OBJ[s['target']]),int(ti[1])-68,28,(255,235,120),OBJ[s['target']]),(int(ti[0])-10,int(ti[1])-34,20,(255,235,120),'▼')])
 v=[bar(L,j,'左眼'),bar(R,j,'右眼'),bar(T,j,'第三视角')]
 r=lambda x:cv2.resize(x,(640,384),interpolation=cv2.INTER_AREA);b=cv2.resize(T,(1280,768),interpolation=cv2.INTER_AREA)
 sy=np.vstack([bar(b,j,'第三视角'),np.hstack([text(r(L),[(10,6,24,(255,255,255),'左眼')]),text(r(R),[(10,6,24,(255,255,255),'右眼')])])]);return v+[sy]
_d=np.load('../repro25/cad.npz');est_h={n:float(np.ptp(_d[n][:,2])) for n in OBJ}
ff=imageio_ffmpeg.get_ffmpeg_exe();W4=[(1280,832),(1280,832),(960,640),(1280,1216)];N=['left','right','third','sync'];P=[]
for (w,h),n in zip(W4,N):P.append(subprocess.Popen([ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','2','-i','-','-r','10','-c:v','libx264','-preset','medium','-crf',{'left':'32','right':'32','third':'25','sync':'28'}[n],'-pix_fmt','yuv420p','-movflags','+faststart',f'video/{M}_{n}.mp4'],stdin=subprocess.PIPE))
with ThreadPoolExecutor(12) as ex:
 for j,v in zip(J,ex.map(frame,J)):
  for p,im in zip(P,v):
   for _ in range(3 if j.get('last') else 1):p.stdin.write(im.tobytes())
  if j['scene']['id']=='run02' and j['k'] in(6,) or j['scene']['id']=='run02' and j.get('last'):cv2.imwrite(f"t/sync{'E' if j.get('last') else 'M'}.jpg",v[3])
for p in P:p.stdin.close();assert p.wait()==0
