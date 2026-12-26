"""dash80 = dash78 + tracking section on CV-014"""
import json,shutil
from pathlib import Path
r=Path(__file__).resolve().parents[1];d=r/'dash80';ui=r/'cathorn-experiments/dashboard'
if not d.exists():shutil.copytree(r/'dash78',d)
shutil.copyfile(r/'real78/real.json',d/'real/data.json')
c=json.load(open(d/'catalog.json'));e=next(x for x in c if x['id']=='CV-014')
add='12-26 更新：配对时加入轮廓形状比较后，验证照片上选错区域的帧从 75 帧降到 22 帧，误差超过 50 mm 的组从 11 组降到 6 组，中位误差基本不变。'
if add not in e['summary']:e['summary']+=add
(d/'catalog.json').write_text(json.dumps(c,ensure_ascii=False,indent=1))
p=ui/'real.html';h=p.read_text()
if 'id="track"' not in h:
 sec='''<section id="track"><h2>四、更新：不再轻易跟到旁边的容器</h2><p><b>2026-12-26。</b>原来只按位置和大小配对，几件玻璃挨着时会选错。新做法多比较轮廓形状，对不上就跳过这一帧。分割和拟合都没有改。</p>
<ol class="pipe"><li><b>第一帧：</b>左眼仍取点中的区域。右眼选平移后与它形状重叠最多、上下位置也对得上的区域，重叠不到 55% 就不选。</li><li><b>之后每一帧：</b>把已拟合出的容器投影到左右眼，与每个候选区域比形状，再减去位置偏差的扣分。两眼一起选总分最高的一对，任一眼形状重叠不到 55% 或离得太远就跳过，沿用上一次估计。</li><li><b>调参与验证：</b>只用格子桌布和白桌布的照片调参，再用花桌布和深色木桌验证。另把验证照片打乱顺序各跑一次，模拟机位跳得更大。昨天已看过全部照片的汇总结果，所以这不是完全没见过的数据。</li></ol>
<div class="scroll"><table><thead><tr><th>照片</th><th>选错的帧 旧 → 新</th><th>误差超过 50 mm 的组 旧 → 新</th><th>不超过 5 mm 的组 旧 → 新</th><th>误差中位 旧 → 新</th><th>90% 不超过 旧 → 新</th><th>没用上的帧 旧 → 新</th></tr></thead><tbody id="tk"></tbody></table></div><p class="muted">选错：选中的区域在任一眼与参考掩码的 IoU 不到 30%。</p>
<div class="callout"><b>配合“连续三帧没有结果就停”，</b>两批验证共 336 组里，误差超过 50 mm 却没有停下的从 8 组降到 3 组。代价是多停了 2 组本来准的（1 → 3）。这条规则来自之前的机械臂闭环，这里是事后按结果计算的。</div>
<div class="callout"><b>仿真没有退步。</b>重放 CV-013 的 200 条录像，图像和路线都不变，误差中位和 90% 分位几乎相同。</div>
<div class="callout warn"><b>没解决的部分。</b>验证里新方法救回 9 组，但也弄坏 4 组。剩下的失败大多从第一帧开始：点中的掩码本身粘连或圈错，新方法会把后面正确的帧当成不对而跳过。</div>
<div class="scroll"><table><thead><tr><th>仿真录像重放</th><th>误差中位 旧 → 新</th><th>90% 不超过 旧 → 新</th><th>选错的帧 旧 → 新</th></tr></thead><tbody id="ts"></tbody></table></div>
<h3 style="margin-top:18px">新旧对照</h3><p class="muted">黄线是选中的区域，绿十字是标注，品红十字是当前估计。</p><div class="tools"><select id="es" aria-label="对照样本"></select><input id="ek" type="range" min="0" max="7" value="0" aria-label="对照第几帧" style="flex:1;max-width:300px;width:auto"></div><div id="ev" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:12px;max-width:820px"></div>
<p class="muted">耗时：每帧配对从约 5 ms 增加到约 16 ms（20 个进程并行时测得，偏大）。</p></section>
'''
 a='<section><h2>逐帧查看</h2>';assert h.count(a)==1;h=h.replace(a,sec+a)
 h=h.replace('<b>下一步：</b>解决挨在一起时跟错目标的问题，再处理带把手的容器。','<b>下一步：</b>解决第一帧掩码粘连的问题，再处理带把手的容器。').replace('<a id="c2"','<a id="c5" download="cv014-tracking.csv">新旧跟踪结果 CSV</a><a id="c2"').replace("['c4',D.sectorcsv]]","['c4',D.sectorcsv],['c5',D.track.csv]]")
 js='''const K=D.track,ar=(a,b)=>a+' → <b>'+b+'</b>'
$('tk').innerHTML=K.table.map(t=>row([t.name,ar(t.old.wrong,t.new.wrong)+' / '+t.new.frames,ar(t.old.big,t.new.big)+' / '+t.new.n,ar(t.old.le5,t.new.le5)+' / '+t.new.n,ar(f(t.old.med),f(t.new.med))+' mm',ar(f(t.old.p90),f(t.new.p90))+' mm',ar(t.old.skip,t.new.skip)])).join('')
$('ts').innerHTML=K.sim.map(t=>row([t.name,ar(f(t.old.med,2),f(t.new.med,2))+' mm',ar(f(t.old.p90,2),f(t.new.p90,2))+' mm',ar(t.old.wrong,t.new.wrong)+' / '+t.new.frames])).join('')
$('es').replaceChildren(...K.ex.map((x,i)=>new Option(x.name,i)))
const WZ={shape_gate:'形状对不上，跳过'}
function pair(){const x=K.ex[+$('es').value],i=+$('ek').value;$('ev').innerHTML=[['旧方法',x.old[i]],['新方法',x.new[i]]].map(([n,y])=>'<figure style="margin:0"><img style="width:100%;border-radius:8px;display:block" alt="'+n+'画面" src="'+y.im+'"><figcaption style="font-size:14px;margin-top:6px"><b>'+n+'</b> · 第 '+(i+1)+' / 8 帧<br>'+(y.e==null?'还没有估计':'误差 '+f(y.e)+' mm')+(y.w?'<br>'+(WZ[y.w]||WY[y.w]||'这一帧没有可用估计'):'')+'</figcaption></figure>').join('')}
$('es').onchange=()=>{$('ek').value=0;pair()};$('ek').oninput=pair;pair()
draw()
}catch(e)'''
 assert h.count('draw()\n}catch(e)')==1;h=h.replace('draw()\n}catch(e)',js);p.write_text(h)
