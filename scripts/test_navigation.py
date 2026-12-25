import http.server,threading,os,sys,json
from playwright.sync_api import sync_playwright
local=not sys.argv[1].startswith('https://')
if local:
 os.chdir(sys.argv[1])
 s=http.server.ThreadingHTTPServer(('127.0.0.1',0),http.server.SimpleHTTPRequestHandler)
 threading.Thread(target=s.serve_forever,daemon=True).start()
 url='http://127.0.0.1:%d/'%s.server_port
else:url=sys.argv[1]
with sync_playwright() as p:
 b=p.chromium.launch(args=['--no-sandbox']);q=b.new_page();err=[];q.on('pageerror',lambda e:(print(e),err.append(str(e))))
 q.goto(url+'?library');q.wait_for_selector('#entries button',timeout=8000)
 entries=q.evaluate("async()=>await (await fetch('catalog.json')).json()")
 expected=[e['id'] for e in entries]
 assert expected==sorted(expected,key=lambda k:(-int(k.split('-')[1]),k.split('-')[2:]))
 assert q.locator('#entries small').evaluate_all("els=>els.map(e=>e.textContent.split('/')[0].trim())")==expected
 for w in (402,1440):
  q.set_viewport_size(dict(width=w,height=860))
  positions=[]
  for j,code in enumerate(expected):
   q.goto(url+('?experiment='+code if j else ''))
   q.wait_for_selector('nav #switch option:nth-child('+str(len(entries))+')',state='attached',timeout=9000)
   sel=q.locator('#switch')
   ids=sel.locator('option').evaluate_all("els=>els.map(e=>e.textContent.split(' · ')[0])")
   assert ids==expected,(code,ids)
   assert sel.evaluate("el=>el.selectedOptions[0].textContent.split(' · ')[0]")==code,code
   if code in ('CV-005','CV-005-D'):q.wait_for_selector('#cupRow option',state='attached',timeout=4000)
   box=sel.bounding_box();back=q.locator('header nav a').bounding_box()
   positions.append(box)
   assert back['x']+back['width']<box['x'] and box['y']==12 and box['height']==36,(code,box,back)
   assert box==positions[0],(code,positions[0],box)
   assert q.evaluate('document.body.scrollWidth')<=w,(w,code)
   if code=='CV-005' and w==402:q.screenshot(path='/tmp/mobile38.png')
  print(w,positions[0],ids,flush=True)
  q.select_option('#switch',label='CV-014 · 真实照片验证');q.wait_for_url('**/real.html');q.wait_for_selector('#main tr:nth-child(6)')
  q.select_option('#switch',label='CV-013 · 闭环压力测试');q.wait_for_url('**/stress.html');q.wait_for_selector('#main tr:nth-child(5)')
  q.select_option('#switch',label='CV-012 · 机器人闭环靠近与抓取');q.wait_for_url('**/robot.html');q.wait_for_selector('#main tr:nth-child(7)')
  q.select_option('#switch',label='CV-011 · 零 CAD 极速流式融合');q.wait_for_url('**/servo.html?experiment=CV-011');q.wait_for_selector('#inspector #fullTable tbody tr:nth-child(32)')
  q.select_option('#switch',label='CV-010 · 多边缘拟合与主动选视角');q.wait_for_url('**/servo.html?experiment=CV-010');q.wait_for_selector('#inspector #fullTable tbody tr:nth-child(24)')
  q.select_option('#switch',label='CV-009 · 硬件选型与机械臂闭环仿真');q.wait_for_url('**/servo.html?experiment=CV-009');q.wait_for_selector('#inspector #fullTable tbody tr:nth-child(24)')
  q.select_option('#switch',label='CV-008 · 三层闭环架构与多工况仿真');q.wait_for_url('**/servo.html?experiment=CV-008');q.wait_for_selector('#inspector #fullTable tbody tr:nth-child(57)')
  q.select_option('#switch',label='CV-007-T · 稠密双目物理上限证明');q.wait_for_url('**/servo.html?experiment=CV-007-T');q.wait_for_selector('#inspector #fullTable tbody tr:nth-child(42)');q.wait_for_selector('#calc-wall1');q.wait_for_selector('#calc-wall3')
  q.select_option('#switch',label='CV-006 · 掩码质量');q.wait_for_url('**/lab.html?mask')
  q.select_option('#switch','CV-005');q.wait_for_selector('#cupGroup')
  q.locator('header nav a').click();q.wait_for_selector('#entries button')
  assert not err,err
