"""dash78 = dash76 + CV-014 (real.html)."""
import json,shutil
from pathlib import Path
r=Path(__file__).resolve().parents[1];src=r/'dash76';d=r/'dash78';ui=r/'cathorn-experiments/dashboard';T=json.load(open(r/'real78/text.json'))
if not d.exists():shutil.copytree(src,d)
(d/'real').mkdir(exist_ok=True);shutil.copyfile(r/'real78/real.json',d/'real/data.json')
c=[e for e in json.load(open(src/'catalog.json')) if e['id']!='CV-014'];c.insert(0,dict(id='CV-014',project='Computer Vision',date='2026-12-25',kind='真实照片验证',title='换成真实照片，玻璃容器还能圈准、定位准吗？',scope='TTD 公开数据 · 600 对真实双目照片 · 5 种透明餐具 · 不重新调参',summary=T['SUMMARY'],viewer='real',rows=[]))
(d/'catalog.json').write_text(json.dumps(c,ensure_ascii=False,indent=1))
h=(ui/'stress.html').read_text();a=h.index('<main>');head=h[:a].replace('闭环压力测试 · Cathorn','真实照片验证 · Cathorn');assert head!=h[:a]
body='''<main>
<p id="failure" role="alert"></p>
<div class="intro"><small>CV-014 · 2026-12-25 · 真实照片</small><h1>换成真实照片，玻璃容器还能圈准、定位准吗？</h1><p>'''+T['LEAD']+'''</p></div>
<section><h2>完整流程</h2><ol class="pipe">'''+T['PIPE']+'''</ol></section>
<section><h2>一、掩码：SAM 3 圈得准不准</h2><p class="muted">每只眼里找与参考掩码重叠最多的区域。只统计标注为可见的容器。IoU 是交并比。</p><div class="scroll"><table><thead><tr><th>容器 / 场景</th><th>单眼样本</th><th>IoU 中位</th><th>IoU 平均</th><th>IoU ≥ 50%</th><th>IoU ≥ 90%</th></tr></thead><tbody id="mask"></tbody></table></div>'''+T['MASK']+'''</section>
<section><h2>二、定位：多看几帧，误差降多少</h2><p class="muted">每组取同一容器的 8 个可见机位。每格是误差中位数，下一行是误差不超过 5 mm 的组数，以及 90% 的组不超过的误差。</p><div class="scroll"><table><thead><tr><th>容器</th><th>1 帧</th><th>2 帧</th><th>4 帧</th><th>8 帧</th><th>8 帧，只从一侧看</th><th>8 帧逐帧估计取中位数</th><th>8 帧，换成参考掩码</th></tr></thead><tbody id="main"></tbody></table></div><img id="chart" alt="误差中位数随帧数的变化" style="width:100%;max-width:860px;border-radius:8px;background:#fff;display:block;margin:14px auto 0">'''+T['READ']+'''</section>
<section><h2>三、只看一帧时，各方法对比</h2><p class="muted">每 5 对照片取 1 对，所有方法用同一批照片和同一套 SAM 3 掩码。每格是误差中位数和误差不超过 10 mm 的次数。</p><div class="scroll"><table><thead id="fh"></thead><tbody id="fs"></tbody></table></div>'''+T['ONE']+'''</section>
<section><h2>逐帧查看</h2><p class="muted">左眼局部放大。黄线是 SAM 3 掩码，绿线是参考掩码，绿十字是标注的抓取点，品红十字是到这一帧为止的估计。每种容器各取较好、中等、较差和最差的一组。</p><div class="tools"><select id="ps" aria-label="样本"></select><button id="prev" aria-label="上一帧">‹</button><input id="k" type="range" min="0" max="7" value="0" aria-label="第几帧"><button id="next" aria-label="下一帧">›</button></div><div id="views" style="max-width:520px;margin-top:12px"></div></section>
<section><h2>耗时</h2>'''+T['TIME']+'''</section>
<section><h2>这个结果不能说明什么</h2>'''+T['LIMITS']+'''</section>
<section><h2>数据下载</h2><div class="tools"><a id="c1" download="cv014-fusion.csv">多帧结果 CSV</a><a id="c4" download="cv014-one-side.csv">单侧机位结果 CSV</a><a id="c2" download="cv014-single.csv">单帧结果 CSV</a><a id="c3" download="cv014-masks.csv">掩码结果 CSV</a></div></section>
<footer>照片和标注来自 <a href="https://zenodo.org/records/10776841">TTD: Transparent Tableware Dataset</a>（Donadi 与 Pretto，RA-L 2024，CC BY 4.0），本页裁剪、提亮并叠加了线条。<a href="./summary.html">交互式全景总结</a></footer></main>
<style>#views img{width:100%;border-radius:8px;display:block}#views figure{margin:0}#views figcaption{font-size:14px;margin-top:8px}.pipe li{margin:8px 0}#k{flex:1;max-width:300px;min-width:90px;width:auto}</style>
<script type="module">
const $=i=>document.getElementById(i),f=(v,n=1)=>v==null||v===''||!isFinite(v)?'—':Number(v).toFixed(n),pc=(a,b)=>(100*a/b).toFixed(1)+'%'
try{
const [cat,D]=await Promise.all(['catalog.json','real/data.json'].map(async u=>{const r=await fetch(u);if(!r.ok)throw Error('数据加载失败 '+r.status);return r.json()}))
const sw=$('switch');sw.replaceChildren(...cat.map(e=>new Option(e.id+' · '+e.kind,e.id)));sw.value='CV-014'
sw.onchange=()=>location.href='./?experiment='+encodeURIComponent(sw.value);addEventListener('pageshow',()=>sw.value='CV-014')
const row=c=>'<tr>'+c.map(x=>'<td>'+x+'</td>').join('')+'</tr>',obj=[...Object.entries(D.names),['all','合计']]
$('mask').innerHTML=[...Object.entries(D.names),...Object.entries(D.scenes),['all','合计']].map(([k,n])=>{const m=D.mask[k];return row([n,m.n,pc(m.med,1),pc(m.mean,1),pc(m.half,m.n),pc(m.nine,m.n)])}).join('')
const cell=t=>'<b>'+f(t.med)+' mm</b><br><small>'+t.le5+' / '+t.n+' · '+f(t.p90)+'</small>'
$('main').innerHTML=obj.map(([k,n])=>row([n,...['fuse1','fuse2','fuse4','fuse8'].map(m=>cell(D.seq['g35/'+k][m])),cell(D.sector[k]),cell(D.seq['g35/'+k].median8),cell(D.seq['ref/'+k].fuse8)])).join('')
const FM={robust:'改进版轮廓拟合',nocad1:'旧单帧轮廓拟合',axis:'左右中线视差',fsgray:'填灰 + FoundationStereo',fsraw:'原图 + FoundationStereo'}
$('fh').innerHTML='<tr><th>容器</th>'+Object.values(FM).map(n=>'<th>'+n+'</th>').join('')+'</tr>'
$('fs').innerHTML=obj.map(([k,n])=>row([n,...Object.keys(FM).map(m=>{const t=D.fs[k][m];return '<b>'+(t.med==null?'过半无输出':f(t.med)+' mm')+'</b><br><small>'+t.le10+' / '+t.n+'</small>'})])).join('')
$('chart').src=D.chart
const WY={cropped:'容器贴到画面边缘，跳过这一帧',track_lost:'跟丢，沿用上次估计',no_pair:'左右眼没配上，沿用上次估计',no_mask:'没有掩码，沿用上次估计',implausible:'估计不合理，沿用上次估计'}
let s=1,k=0;$('ps').replaceChildren(...D.replay.map((r,i)=>new Option(r.name,i)));$('ps').value=s
function draw(){const F=D.replay[s].f;k=Math.max(0,Math.min(k,F.length-1));$('k').max=F.length-1;$('k').value=k;const x=F[k]
 $('views').innerHTML='<figure><img alt="左眼局部画面" src="'+x.im+'"><figcaption>第 '+(k+1)+' / '+F.length+' 帧，已融合 '+x.u+' 帧 · <b>误差 '+f(x.e)+' mm</b>'+(x.i==null?'':' · 选中区域与参考的 IoU '+pc(x.i,1))+(x.w?'<br>'+(WY[x.w]||'这一帧没有可用估计'):'')+(x.i!=null&&x.i<.1?'<br>选中的是别的物体':'')+'</figcaption></figure>'}
$('ps').onchange=()=>{s=+$('ps').value;k=0;draw()};$('k').oninput=()=>{k=+$('k').value;draw()};$('prev').onclick=()=>{k--;draw()};$('next').onclick=()=>{k++;draw()}
for(const [i,t] of [['c1',D.csv],['c2',D.single],['c3',D.masks],['c4',D.sectorcsv]])$(i).href=URL.createObjectURL(new Blob([t],{type:'text/csv'}))
draw()
}catch(e){$('failure').textContent=e.message}
</script></body></html>
'''
(ui/'real.html').write_text(head+body)
p=ui/'index.html';i=p.read_text()
if "'real'" not in i:
 i=i.replace(" else if(x.viewer==='stress')"," else if(x.viewer==='real')location.replace('real.html')\n else if(x.viewer==='stress')",1).replace(" if(catalog[i].viewer==='stress'){"," if(catalog[i].viewer==='real'){location.href='real.html';return}\n if(catalog[i].viewer==='stress'){",1);assert i.count("'real'")==2;p.write_text(i)
p=r/'cathorn-experiments/scripts/build.py';s=p.read_text()
if '"real"' not in s:
 s=s.replace('    if e.get("viewer") == "stress":\n','''    if e.get("viewer") == "real":
        import csv, io, statistics
        real = json.loads((data / "real/data.json").read_text())
        assets.add("real/data.json")
        last = [x for x in csv.DictReader(io.StringIO(real["csv"])) if x["step"] == "8" and x["mask"] != "reference"]
        t = real["seq"]["g35/all"]["fuse8"]
        errors = [float(x["error_mm"]) if x["error_mm"] else float("inf") for x in last]
        if len(last) != t["n"] or abs(statistics.median(errors) - t["med"]) > 0.02 or len(real["replay"]) != 20:
            raise ValueError("Real-photo summary does not match trials")
    if e.get("viewer") == "stress":
''',1).replace('if any(e.get("viewer") == "stress" for e in catalog):\n','''if any(e.get("viewer") == "real" for e in catalog):
    pages.add("real.html")
    shutil.copyfile(root / "dashboard/real.html", dest / "real.html")
if any(e.get("viewer") == "stress" for e in catalog):
''',1);assert s.count('"real"')==2;p.write_text(s)
p=r/'cathorn-experiments/scripts/test_navigation.py';s=p.read_text()
if 'CV-014' not in s:p.write_text(s.replace("  q.select_option('#switch',label='CV-013","  q.select_option('#switch',label='CV-014 · 真实照片验证');q.wait_for_url('**/real.html');q.wait_for_selector('#main tr:nth-child(6)')\n  q.select_option('#switch',label='CV-013",1))
