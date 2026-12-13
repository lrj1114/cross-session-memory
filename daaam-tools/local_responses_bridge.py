"""Local Chat Completions adapter for the unmodified DAAAM Responses tool loop.
Only protocol conversion lives here. No map facts, answers or tool results are generated
by this adapter; official registry executes model-selected calls.
"""
import json,time,uuid,os
from types import SimpleNamespace
import requests

class LocalResponsesBridge:
    def __init__(self, endpoint='http://127.0.0.1:8767/v1', model='Qwen3-4B-Q4_K_M'):
        self.endpoint=os.environ.get('DAAAM_LOCAL_ENDPOINT',endpoint).rstrip('/');self.model=os.environ.get('DAAAM_LOCAL_MODEL',model);self.responses=self;self.calls=[]
        self.session=requests.Session();self.session.trust_env=False
    def _messages(self,instructions,items):
        messages=[{'role':'system','content':instructions+' /no_think'}]
        pending=[]
        def flush():
            if pending:
                messages.append({'role':'assistant','content':None,'tool_calls':list(pending)});pending.clear()
        for item in items:
            if not isinstance(item,dict):item=vars(item)
            typ=item.get('type')
            if typ=='function_call':
                pending.append({'id':item['call_id'],'type':'function','function':{'name':item['name'],'arguments':item['arguments']}});continue
            flush()
            if typ=='function_call_output':messages.append({'role':'tool','tool_call_id':item['call_id'],'content':item['output']})
            elif typ=='message' or 'role' in item:
                content=item.get('content','')
                if isinstance(content,list):
                    if any(x.get('type') in ('input_image','image_url') for x in content):
                        raise ValueError('This text-only local comparison does not accept image inputs')
                    content='\n'.join(x.get('text','') for x in content)
                messages.append({'role':item.get('role','assistant'),'content':content})
        flush();return messages
    def _request(self,instructions,items,tools=None,schema=None):
        payload={'model':self.model,'messages':self._messages(instructions,items),'temperature':0,'seed':0,'max_tokens':int(os.environ.get('DAAAM_LOCAL_MAX_TOKENS','1536')),'chat_template_kwargs':{'enable_thinking':False}}
        if tools:payload['tools']=[{'type':'function','function':{k:v for k,v in t.items() if k!='type'}} for t in tools];payload['tool_choice']='auto'
        if schema:payload['response_format']={'type':'json_schema','json_schema':{'name':'daaam_answer','strict':True,'schema':schema}}
        start=time.monotonic();r=self.session.post(self.endpoint+'/chat/completions',json=payload,timeout=180)
        if not r.ok:
            self.calls.append({'wall_seconds':time.monotonic()-start,'request':payload,'http_status':r.status_code,'error_body':r.text[:12000]})
            r.raise_for_status()
        body=r.json()
        self.calls.append({'wall_seconds':time.monotonic()-start,'request':payload,'response':body})
        msg=body['choices'][0]['message'];outputs=[]
        if msg.get('content'):outputs.append(SimpleNamespace(type='message',role='assistant',content=[{'type':'output_text','text':msg['content']}]))
        for call in msg.get('tool_calls',[]):outputs.append(SimpleNamespace(type='function_call',call_id=call.get('id') or 'call_'+uuid.uuid4().hex,name=call['function']['name'],arguments=call['function']['arguments']))
        return SimpleNamespace(output=outputs,output_text=msg.get('content') or '',usage=body.get('usage',{}),status='completed')
    def create(self,*,instructions,input,tools=None,**kwargs):return self._request(instructions,input,tools)
    def parse(self,*,instructions="Return the requested structured output.",input,text_format,**kwargs):
        instructions += os.environ.get('DAAAM_LOCAL_FORMAT_NOTE','')
        schema=text_format.model_json_schema()
        if os.environ.get('DAAAM_LOCAL_BOUND_FORMAT','0')=='1':
            for field in ['reasoning','answer']:
                prop=schema.get('properties',{}).get(field,{})
                if prop.get('type')=='string':prop['maxLength']=1200
            input=list(input)+[{'type':'message','role':'user','content':'Return the final answer as the requested JSON using only the preceding evidence. Do not request tools. Keep reasoning to a brief evidence summary, at most 120 words. Do not repeat the previous response.'}]
        result=self._request(instructions,input,schema=schema)
        result.output_parsed=text_format.model_validate_json(result.output_text);return result
