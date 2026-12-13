// Exercise page controllers with a minimal DOM and real read-only HTTP responses.
// This is not a browser rendering or visual-accuracy test.
const fs=require('fs'),vm=require('vm'),http=require('http'),path=require('path');
const root='/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide';
async function test(name,search){
 const map={},pending=new Set(),errors=[];
 class Element{constructor(tag){this.tagName=tag;this.children=[];this._value='';this.selectedIndex=0;this.hidden=false;this.textContent='';this.checked=false}appendChild(e){this.children.push(e);return e}append(){Array.prototype.forEach.call(arguments,e=>this.appendChild(e))}replaceChildren(){this.children=[];this.append.apply(this,arguments)}scrollIntoView(){}set id(x){this._id=x;map[x]=this}get id(){return this._id}set value(x){this._value=x}get value(){return this.children[this.selectedIndex]&&this.tagName==='select'?this.children[this.selectedIndex].value:this._value}}
 const document={createElement:tag=>new Element(tag),getElementById:id=>map[id]||(map[id]=new Element(['asof','from','to','kind'].includes(id)?'select':'div'))};
 const fetch=url=>{let task=new Promise((resolve,reject)=>{http.get(new URL(url,'http://127.0.0.1:8766/guide/'),res=>{let body='';res.setEncoding('utf8');res.on('data',c=>body+=c);res.on('end',()=>resolve({ok:res.statusCode===200,status:res.statusCode,json:()=>Promise.resolve(JSON.parse(body))}))}).on('error',reject)});pending.add(task);task.then(()=>pending.delete(task),e=>{pending.delete(task);errors.push(String(e))});return task};
 const context={document,fetch,URL,URLSearchParams:require('url').URLSearchParams,location:{search:search||'',hash:'',reload:()=>{}},setInterval:()=>0,console};
 const source=fs.readFileSync(path.join(root,name),'utf8').split('<script>')[1].split('</script>')[0];vm.runInNewContext(source,context,{filename:name});
 async function settle(){for(let i=0;i<100;i++){await new Promise(r=>setTimeout(r,40));if(!pending.size){await new Promise(r=>setTimeout(r,60));if(!pending.size)return}}throw Error('HTTP controller timeout')}
 await settle();if(errors.length)throw Error(errors.join(';'));
 if(name==='跨期实体记忆.html'){
  if(map.rows.children.length!==61)throw Error('Expected 61 fire single-date observations; '+map.status.textContent);
  await map.rows.children[0].children[3].children[0].onclick();await settle();if(map.detail.hidden||!map.evidence.children.length)throw Error('No detail evidence rendered');
  console.log(name+': 61 fire rows and selected history rendered; specialist evidence embedded');
 }else if(name==='消防器材单期证据.html'){
  if(map.rows.children.length!==72)throw Error('Expected 72 source rows');map.kind.value='消防栓';map.kind.onchange();if(map.rows.children.length!==5)throw Error('Expected 5 hydrant source rows');map.rows.children[0].children[3].children[0].onclick();if(!map.image.src.includes('/frame?'))throw Error('Missing raw frame link');console.log(name+': 72 source rows, 5 hydrant rows and raw frame selection rendered');
 }else{
  if(map.results.children.length!==6)throw Error('Expected 6 checkpoint sections; '+map.status.textContent);console.log(name+': 6 checkpoint sections rendered; '+map.status.textContent);
 }
}
(async()=>{await test('跨期实体记忆.html','?category=fire');await test('消防器材单期证据.html');await test('真实视频自动器材计数.html')})().catch(e=>{console.error(e.stack);process.exitCode=1});
