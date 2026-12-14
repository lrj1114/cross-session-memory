import http.client,json,time
from pathlib import Path
report={'fixture':'Ordinary loopback TCP only; no VS Code tunnel or shared replay','checks':[],'connections':{}}
for site,(port,prefix) in enumerate([(8788,''),(8786,'/online'),(8878,'/online')]):
 client=http.client.HTTPConnection('127.0.0.1',port,timeout=20);ports=[]
 def request(method,path,body=None,headers=None):
  client.request(method,prefix+path,body=body,headers=headers or {})
  ports.append(client.sock.getsockname()[1]);r=client.getresponse();raw=r.read();return r,raw
 def check(name,condition):
  assert condition,f'{port}: {name}'
  report['checks'].append(f'{port}: {name}')
 for at in range(site*3,site*3+3):
  r,raw=request('POST','/api/replay/advance',json.dumps({'time':at}),{'Content-Type':'application/json'})
  data=json.loads(raw);check(f'POST cursor {at} returns HTTP 200',r.status==200)
 check('consecutive POST requests use the same TCP connection',len(set(ports))==1)
 r,raw=request('HEAD','/api/health');check('HEAD JSON has no body',r.status==200 and raw==b'' and int(r.getheader('Content-Length'))>0)
 r,raw=request('GET','/api/health');check('GET after HEAD parses without leftover body',r.status==200 and json.loads(raw)['status']=='ready')
 r,raw=request('HEAD','/video',headers={'Range':'bytes=0-'})
 check('open-ended video HEAD is bounded to 1 MiB',r.status==206 and int(r.getheader('Content-Length'))==1048576 and raw==b'')
 check('video Content-Range retains the full resource size',r.getheader('Content-Range')=='bytes 0-1048575/83960311')
 r,raw=request('GET','/video',headers={'Range':'bytes=0-'})
 check('open-ended video GET sends exactly the advertised 1 MiB',r.status==206 and len(raw)==1048576)
 r,raw=request('GET','/api/health');check('JSON after video range remains clean on same connection',r.status==200 and json.loads(raw)['status']=='ready' and len(set(ports))==1)
 report['connections'][str(port)]={'requests':len(ports),'tcp_connections':len(set(ports))}
 client.close()
report['count']=len(report['checks'])
Path('artifacts/online/browser/local-transport-validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
