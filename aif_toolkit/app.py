import hmac
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from .vanguard import Vanguard
from .salvia import SalviaSession, SalviaError
from .errors import GatewayError
from .adapters import to_chat_messages, tools_to_chat, tool_choice_to_chat, to_responses, visible_text

def ident(prefix): return prefix + uuid.uuid4().hex

def error_response(request, exc):
    if request.url.path.endswith('/messages'):
        kind = {400:'invalid_request_error', 401:'authentication_error', 403:'permission_error', 429:'rate_limit_error', 529:'overloaded_error'}.get(exc.status, 'api_error')
        error = {'type':kind, 'message':exc.message}
        if exc.code: error['code'] = exc.code
        return JSONResponse({'type':'error', 'error':error, 'request_id':ident('req_')}, status_code=exc.status)
    return JSONResponse({'error': {'message':exc.message, 'type':'invalid_request_error' if exc.status < 500 else 'server_error', 'code':exc.code}}, status_code=exc.status)

def text_content(value):
    if isinstance(value, str): return value
    if isinstance(value, list) and all(isinstance(x, dict) and x.get('type') in ('text','input_text','output_text') and isinstance(x.get('text'), str) for x in value):
        return ''.join(x['text'] for x in value)
    raise GatewayError(400, 'Only text content is supported by this gateway.')

def normalize(body, api):
    if not isinstance(body, dict): raise GatewayError(400, 'Request body must be an object.')
    allowed_common = {'model','stream','temperature','top_p','tools','tool_choice','parallel_tool_calls','reasoning_mode'}
    allowed = {'messages':allowed_common|{'messages','system','max_tokens','stop_sequences'}, 'chat':allowed_common|{'messages','max_tokens','max_completion_tokens','stop','reasoning_mode'}, 'responses':allowed_common|{'input','instructions','max_output_tokens','reasoning_mode'}}[api]
    unknown = set(body) - allowed
    if unknown: raise GatewayError(400, 'Unsupported request fields: ' + ', '.join(sorted(unknown)))
    if not isinstance(body.get('model'), str) or not body['model']: raise GatewayError(400, 'model is required.')
    if 'stream' in body and not isinstance(body['stream'], bool): raise GatewayError(400, 'stream must be a boolean.')
    if body.get('reasoning_mode', 'summary') not in ('off','summary'): raise GatewayError(400, 'reasoning_mode must be summary or off.')
    messages = []
    if api == 'messages' and 'system' in body: messages.append({'role':'system','content':text_content(body['system'])})
    if api == 'responses' and 'instructions' in body: messages.append({'role':'system','content':text_content(body['instructions'])})
    inp = body.get('input') if api == 'responses' else body.get('messages')
    messages.extend(to_chat_messages(inp, api))
    if not any(m['role'] in ('user','tool') for m in messages): raise GatewayError(400, 'At least one user or tool result message is required.')
    maximum = body.get('max_tokens', body.get('max_completion_tokens', body.get('max_output_tokens')))
    if api == 'messages' and maximum is None: raise GatewayError(400, 'max_tokens is required.')
    if maximum is not None and (isinstance(maximum,bool) or not isinstance(maximum,int) or maximum < 1): raise GatewayError(400, 'Maximum tokens must be a positive integer.')
    opts = {k:body[k] for k in ('temperature','top_p') if k in body}
    if 'tools' in body: opts['tools'] = tools_to_chat(body['tools'],api)
    if 'tool_choice' in body:
        opts['tool_choice'], parallel = tool_choice_to_chat(body['tool_choice'],api)
        if parallel is False: opts['parallel_tool_calls'] = False
    if 'parallel_tool_calls' in body: opts['parallel_tool_calls'] = body['parallel_tool_calls']
    if maximum is not None: opts['max_tokens'] = maximum
    stop = body.get('stop_sequences', body.get('stop'))
    if stop is not None: opts['stop'] = stop
    return messages, opts

@asynccontextmanager
async def lifespan(app):
    if os.getenv('VANGUARD_DISABLED') != '1':
        app.state.classifier = await run_in_threadpool(Vanguard)
    else: app.state.classifier = None
    if os.getenv('AIF_CLI_RUNTIME') == '1':
        print('Gateway ready.', flush=True)
    yield

app = FastAPI(title='AIF Anthropic Toolkit', lifespan=lifespan)
@app.exception_handler(GatewayError)
async def gateway_error(request, exc): return error_response(request, exc)

@app.get('/health')
async def health(request:Request):
    return {'status':'ok', 'vanguard':'enabled' if request.app.state.classifier else 'disabled', 'salvia':'configured' if os.getenv('SALVIA_ENABLED','1') != '0' else 'disabled'}

async def upstream(messages, opts, model, stream):
    base = os.getenv('UPSTREAM_BASE_URL','').rstrip('/')
    if not base: raise GatewayError(503, 'UPSTREAM_BASE_URL is not configured.')
    style = os.getenv('UPSTREAM_API','chat').lower()
    if style not in ('chat','responses'): raise GatewayError(503, 'UPSTREAM_API must be chat or responses.')
    selected = os.getenv('UPSTREAM_MODEL') or model
    payload = {'model':selected, 'stream':stream}
    if style == 'chat': payload.update(messages=messages, **opts)
    else:
        items, converted_opts = to_responses(messages,opts)
        payload['input'] = items
        payload.update(converted_opts)
    headers = {'Authorization':'Bearer '+os.getenv('UPSTREAM_API_KEY','')} if os.getenv('UPSTREAM_API_KEY') else {}
    client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=15))
    try:
        req = client.build_request('POST', base + ('/chat/completions' if style=='chat' else '/responses'), json=payload, headers=headers)
        response = await client.send(req, stream=stream)
        if response.is_error:
            await response.aread()
            status = response.status_code if response.status_code in (400,401,403,404,429,529) else 502
            raise GatewayError(status, f'Upstream request failed (HTTP {response.status_code}).', 'upstream_error')
        return client, response, style
    except GatewayError:
        await client.aclose(); raise
    except httpx.HTTPError:
        await client.aclose(); raise GatewayError(502, 'Unable to connect to upstream.', 'upstream_error')

def parse_complete(data, style):
    if style == 'chat':
        choice = data['choices'][0]
        msg = choice['message']
        if msg.get('function_call') or (msg.get('content') is not None and not isinstance(msg.get('content'), str)): raise ValueError('Unsupported upstream output')
        calls=msg.get('tool_calls') or []
        for call in calls:
            if call.get('type')!='function' or not isinstance(call.get('id'),str) or not isinstance(call.get('function',{}).get('name'),str) or not isinstance(call['function'].get('arguments'),str): raise ValueError('Unsupported tool output')
        usage = data.get('usage') or {}
        return msg.get('content') or '', choice.get('finish_reason'), usage.get('prompt_tokens',0), usage.get('completion_tokens',0), calls
    if data.get('status') not in (None,'completed','incomplete'): raise ValueError('Upstream response did not complete')
    out=[]; calls=[]
    for item in data.get('output',[]):
        if item.get('type') == 'reasoning': continue
        if item.get('type') == 'function_call':
            if not all(isinstance(item.get(k),str) for k in ('call_id','name','arguments')): raise ValueError('Invalid function call')
            calls.append({'id':item['call_id'],'type':'function','function':{'name':item['name'],'arguments':item['arguments']}}); continue
        if item.get('type') != 'message': raise ValueError('Unsupported upstream output')
        for part in item.get('content',[]):
            if part.get('type') != 'output_text': raise ValueError('Unsupported upstream output')
            out.append(part['text'])
    usage = data.get('usage') or {}
    return ''.join(out), 'length' if data.get('status')=='incomplete' else ('tool_calls' if calls else 'stop'), usage.get('input_tokens',0), usage.get('output_tokens',0), calls

def format_result(api, model, text, finish, inp, out, id, calls=None):
    now=int(time.time()); calls=calls or []
    if api=='messages':
        blocks=[{'type':'text','text':text}] if text else []
        for c in calls:
            args=json.loads(c['function']['arguments'])
            if not isinstance(args,dict): raise ValueError('Tool input is not an object')
            blocks.append({'type':'tool_use','id':c['id'],'name':c['function']['name'],'input':args})
        return {'id':id,'type':'message','role':'assistant','model':model,'content':blocks,'stop_reason':'max_tokens' if finish=='length' else 'tool_use' if calls else 'end_turn','stop_sequence':None,'usage':{'input_tokens':inp,'output_tokens':out}}
    if api=='chat':
        message={'role':'assistant','content':text or None}
        if calls: message['tool_calls']=calls
        return {'id':id,'object':'chat.completion','created':now,'model':model,'choices':[{'index':0,'message':message,'finish_reason':finish or ('tool_calls' if calls else 'stop')}], 'usage':{'prompt_tokens':inp,'completion_tokens':out,'total_tokens':inp+out}}
    output=[]
    if text: output.append({'id':ident('msg_'),'type':'message','role':'assistant','status':'completed','content':[{'type':'output_text','text':text,'annotations':[]}]})
    for c in calls: output.append({'id':ident('fc_'),'type':'function_call','call_id':c['id'],'name':c['function']['name'],'arguments':c['function']['arguments'],'status':'completed'})
    return {'id':id,'object':'response','created_at':now,'status':'incomplete' if finish=='length' else 'completed','model':model,'output':output,'usage':{'input_tokens':inp,'output_tokens':out,'total_tokens':inp+out},'error':None,'incomplete_details':{'reason':'max_output_tokens'} if finish=='length' else None}

def sse(data, event=None): return (('event: '+event+'\n') if event else '')+'data: '+json.dumps(data, separators=(',',':'))+'\n\n'

async def upstream_events(response, style):
    data_lines=[]
    async for line in response.aiter_lines():
        if line.startswith('data:'): data_lines.append(line[5:].lstrip())
        elif not line and data_lines:
            raw='\n'.join(data_lines); data_lines=[]
            if raw == '[DONE]':
                if style == 'chat': yield ('done',None)
                return
            obj=json.loads(raw)
            if style=='chat':
                if obj.get('error'): raise ValueError('Upstream stream error')
                for choice in obj.get('choices',[]):
                    delta=choice.get('delta') or {}
                    if delta.get('function_call') or delta.get('refusal'): raise ValueError('Unsupported upstream output')
                    for call in delta.get('tool_calls') or []: yield ('tool_delta',call)
                    reasoning=delta.get('reasoning_content') or delta.get('reasoning')
                    if isinstance(reasoning,str): yield ('reasoning',reasoning)
                    if isinstance(delta.get('content'),str): yield ('text',delta['content'])
                    if choice.get('finish_reason'): yield ('finish',choice['finish_reason'])
                if obj.get('usage'): yield ('usage',obj['usage'])
            else:
                typ=obj.get('type','')
                if typ in ('response.reasoning_text.delta','response.reasoning_summary_text.delta'): yield ('reasoning',obj.get('delta',''))
                elif typ=='response.output_text.delta': yield ('text',obj.get('delta',''))
                elif typ in ('response.failed','error','response.incomplete'): raise ValueError('Upstream stream failed or incomplete')
                elif typ=='response.output_item.added':
                    item=obj.get('item',{})
                    if item.get('type') == 'function_call': yield ('tool_delta',{'index':obj.get('output_index',0),'id':item.get('call_id'),'type':'function','function':{'name':item.get('name',''),'arguments':''}})
                    elif item.get('type') not in ('message','reasoning'): raise ValueError('Unsupported upstream output')
                elif typ=='response.function_call_arguments.delta': yield ('tool_delta',{'index':obj.get('output_index',0),'function':{'arguments':obj.get('delta','')}})
                elif typ=='response.completed':
                    yield ('usage',obj.get('response',{}).get('usage') or {})
                    yield ('finish','stop')
                    yield ('done',None)
                    return
    raise ValueError('Upstream stream ended without a completion event')

async def output_stream(api, model, client, response, style, session=None):
    id=ident({'messages':'msg_','chat':'chatcmpl_','responses':'resp_'}[api]); item_id=ident('msg_'); reasoning_id=ident('rs_'); now=int(time.time())
    text=''; summary=''; finish='stop'; usage={}; seq=0; completed=False; tool_parts={}; text_started=False; thinking_started=False; thinking_closed=False
    text_index=0
    def event(event_type, **fields):
        nonlocal seq
        seq+=1
        return sse({'type':event_type,'sequence_number':seq-1,**fields},event_type)
    def chunk(delta, finish_reason=None):
        return sse({'id':id,'object':'chat.completion.chunk','created':now,'model':model,'choices':[{'index':0,'delta':delta,'finish_reason':finish_reason}]})
    def summary_events(updates):
        nonlocal summary,thinking_started,text_index
        result=[]
        for title,note in updates:
            if api=='chat':
                if title: result.append(chunk({'reasoning_title':title}))
                delta=('\n' if summary else '')+note
                result.append(chunk({'reasoning_content':delta})); summary+=delta
            else:
                delta=('\n' if summary else '')+((title+'\n') if title else '')+note
                if not thinking_started:
                    thinking_started=True; text_index=1
                    if api=='messages': result.append(sse({'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':'','signature':''}},'content_block_start'))
                    else:
                        result.append(event('response.output_item.added',output_index=0,item={'id':reasoning_id,'type':'reasoning','summary':[]}))
                        result.append(event('response.reasoning_summary_part.added',item_id=reasoning_id,output_index=0,summary_index=0,part={'type':'summary_text','text':''}))
                if api=='messages': result.append(sse({'type':'content_block_delta','index':0,'delta':{'type':'thinking_delta','thinking':delta}},'content_block_delta'))
                else: result.append(event('response.reasoning_summary_text.delta',item_id=reasoning_id,output_index=0,summary_index=0,delta=delta))
                summary+=delta
        return result
    def close_thinking():
        nonlocal thinking_closed
        if not thinking_started or thinking_closed: return []
        thinking_closed=True
        if api=='messages':
            return [sse({'type':'content_block_delta','index':0,'delta':{'type':'signature_delta','signature':''}},'content_block_delta'),sse({'type':'content_block_stop','index':0},'content_block_stop')]
        return [event('response.reasoning_summary_text.done',item_id=reasoning_id,output_index=0,summary_index=0,text=summary),event('response.reasoning_summary_part.done',item_id=reasoning_id,output_index=0,summary_index=0,part={'type':'summary_text','text':summary}),event('response.output_item.done',output_index=0,item={'id':reasoning_id,'type':'reasoning','summary':[{'type':'summary_text','text':summary}]})]
    def start_text():
        nonlocal text_started
        if text_started: return []
        text_started=True
        if api=='messages': return [sse({'type':'content_block_start','index':text_index,'content_block':{'type':'text','text':''}},'content_block_start')]
        if api=='responses': return [event('response.output_item.added',output_index=text_index,item={'id':item_id,'type':'message','role':'assistant','status':'in_progress','content':[]}),event('response.content_part.added',item_id=item_id,output_index=text_index,content_index=0,part={'type':'output_text','text':'','annotations':[]})]
        return []
    try:
        if api=='messages':
            msg=format_result(api,model,'',None,0,0,id); msg['content']=[]; msg['stop_reason']=None
            yield sse({'type':'message_start','message':msg},'message_start')
        elif api=='chat': yield chunk({'role':'assistant'})
        else:
            initial={'id':id,'object':'response','created_at':now,'status':'in_progress','model':model,'output':[], 'error':None,'incomplete_details':None,'usage':None}
            yield event('response.created',response=initial); yield event('response.in_progress',response=initial)
        async for kind, value in upstream_events(response,style):
            if kind=='reasoning':
                if session and not text_started and not thinking_closed:
                    for e in summary_events(await session.add(value)): yield e
            elif kind=='text':
                if session and not text_started:
                    for e in summary_events(await session.add('',flush=True)): yield e
                for e in close_thinking(): yield e
                for e in start_text(): yield e
                text+=value
                if api=='messages': yield sse({'type':'content_block_delta','index':text_index,'delta':{'type':'text_delta','text':value}},'content_block_delta')
                elif api=='chat': yield chunk({'content':value})
                else: yield event('response.output_text.delta',item_id=item_id,output_index=text_index,content_index=0,delta=value,logprobs=[])
            elif kind=='tool_delta':
                i=value.get('index',0); call=tool_parts.setdefault(i,{'id':'','type':'function','function':{'name':'','arguments':''}})
                if value.get('id'): call['id']+=value['id']
                function=value.get('function') or {}; call['function']['name']+=function.get('name') or ''; call['function']['arguments']+=function.get('arguments') or ''
            elif kind=='finish': finish=value
            elif kind=='usage': usage=value
            elif kind=='done': completed=True
        if not completed: raise ValueError('Upstream stream incomplete')
        if session and not text_started:
            for e in summary_events(await session.add('',flush=True)): yield e
        for e in close_thinking(): yield e
        calls=[tool_parts[i] for i in sorted(tool_parts)]
        for call in calls:
            if not call['id'] or not call['function']['name'] or not isinstance(json.loads(call['function']['arguments']),dict): raise ValueError('Invalid streamed tool call')
        if calls: finish='tool_calls' if finish!='length' else finish
        inp=usage.get('input_tokens',usage.get('prompt_tokens',0)); out=usage.get('output_tokens',usage.get('completion_tokens',0))
        if api=='messages':
            if text_started: yield sse({'type':'content_block_stop','index':text_index},'content_block_stop')
            for index,call in enumerate(calls,text_index+int(text_started)):
                yield sse({'type':'content_block_start','index':index,'content_block':{'type':'tool_use','id':call['id'],'name':call['function']['name'],'input':{}}},'content_block_start')
                yield sse({'type':'content_block_delta','index':index,'delta':{'type':'input_json_delta','partial_json':call['function']['arguments']}},'content_block_delta')
                yield sse({'type':'content_block_stop','index':index},'content_block_stop')
            yield sse({'type':'message_delta','delta':{'stop_reason':'max_tokens' if finish=='length' else 'tool_use' if calls else 'end_turn','stop_sequence':None},'usage':{'output_tokens':out}},'message_delta')
            yield sse({'type':'message_stop'},'message_stop')
        elif api=='chat':
            if calls: yield chunk({'tool_calls':[{'index':i,**c} for i,c in enumerate(calls)]})
            yield chunk({},finish); yield 'data: [DONE]\n\n'
        else:
            output=[]
            if thinking_started: output.append({'id':reasoning_id,'type':'reasoning','summary':[{'type':'summary_text','text':summary}]})
            if text_started:
                part={'type':'output_text','text':text,'annotations':[]}; item={'id':item_id,'type':'message','role':'assistant','status':'completed','content':[part]}
                yield event('response.output_text.done',item_id=item_id,output_index=text_index,content_index=0,text=text,logprobs=[])
                yield event('response.content_part.done',item_id=item_id,output_index=text_index,content_index=0,part=part)
                yield event('response.output_item.done',output_index=text_index,item=item); output.append(item)
            for call in calls:
                index=len(output); function={'id':ident('fc_'),'type':'function_call','call_id':call['id'],'name':call['function']['name'],'arguments':'','status':'in_progress'}
                yield event('response.output_item.added',output_index=index,item=function)
                yield event('response.function_call_arguments.delta',item_id=function['id'],output_index=index,delta=call['function']['arguments'])
                yield event('response.function_call_arguments.done',item_id=function['id'],output_index=index,name=call['function']['name'],arguments=call['function']['arguments'])
                function={**function,'arguments':call['function']['arguments'],'status':'completed'}
                yield event('response.output_item.done',output_index=index,item=function); output.append(function)
            result=format_result(api,model,text,finish,inp,out,id,calls); result['output']=output
            yield event('response.incomplete' if finish=='length' else 'response.completed',response=result)
    except (ValueError, KeyError, TypeError, httpx.HTTPError, SalviaError):
        if api=='messages': yield sse({'type':'error','error':{'type':'api_error','message':'Upstream or Salvia stream failed.'}},'error')
        elif api=='chat': yield sse({'error':{'type':'server_error','message':'Upstream or Salvia stream failed.','code':'gateway_error'}})
        else: yield event('error',code='gateway_error',message='Upstream or Salvia stream failed.',param=None)
    finally:
        if session: await session.close()
        await response.aclose(); await client.aclose()

def raw_reasoning(data,style):
    if style=='chat':
        msg=data['choices'][0]['message']
        raw=msg.get('reasoning_content') or msg.get('reasoning') or ''
        return raw if isinstance(raw,str) else ''
    pieces=[]
    for item in data.get('output',[]):
        if item.get('type')!='reasoning': continue
        for part in (item.get('content') or item.get('summary') or []):
            if isinstance(part,dict) and isinstance(part.get('text'),str): pieces.append(part['text'])
    return '\n'.join(pieces)

def add_summary(result,api,title,notes):
    if not notes: return result
    summary='\n'.join(notes)
    if api=='chat':
        msg=result['choices'][0]['message']; msg['reasoning_content']=summary
        if title: msg['reasoning_title']=title
    elif api=='messages':
        result['content'].insert(0,{'type':'thinking','thinking':((title+'\n') if title else '')+summary,'signature':''})
    else:
        result['output'].insert(0,{'id':ident('rs_'),'type':'reasoning','summary':[{'type':'summary_text','text':((title+'\n') if title else '')+summary}]})
    return result

async def handle(request:Request, api:str):
    key=os.getenv('GATEWAY_API_KEY')
    supplied=request.headers.get('x-api-key') or request.headers.get('authorization','').removeprefix('Bearer ')
    if key and not hmac.compare_digest(key,supplied): raise GatewayError(401,'Invalid gateway API key.','invalid_api_key')
    try: body=await request.json()
    except (ValueError, UnicodeDecodeError): raise GatewayError(400,'Invalid JSON body.')
    messages, opts=normalize(body,api)
    classifier=request.app.state.classifier
    if classifier:
        try:
            for message in messages:
                if message['role']=='user':
                    prompt=visible_text(message.get('content'))
                    if not prompt: continue
                    result=await run_in_threadpool(classifier.classify,prompt)
                    if result['triggered']: raise GatewayError(400,'Request blocked by AIF Vanguard: '+', '.join(result['triggered']), 'vanguard_blocked')
        except GatewayError: raise
        except Exception: raise GatewayError(503,'Vanguard classification failed. Request was not forwarded.','classifier_unavailable')
    enabled=os.getenv('SALVIA_ENABLED','1') != '0'
    if not enabled and body.get('reasoning_mode')=='summary': raise GatewayError(503,'Salvia is disabled.','salvia_unavailable')
    mode=body.get('reasoning_mode','summary' if enabled else 'off')
    question=next((visible_text(m.get('content')) for m in reversed(messages) if m['role']=='user'), '')
    session=SalviaSession(question) if mode=='summary' else None
    try: client,response,style=await upstream(messages,opts,body['model'],body.get('stream',False))
    except Exception:
        if session: await session.close()
        raise
    if body.get('stream',False): return StreamingResponse(output_stream(api,body['model'],client,response,style,session),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
    try:
        data=response.json()
        text,finish,inp,out,calls=parse_complete(data,style)
        result=format_result(api,body['model'],text,finish,inp,out,ident({'messages':'msg_','chat':'chatcmpl_','responses':'resp_'}[api]),calls)
        if session:
            raw=raw_reasoning(data,style)
            if raw:
                updates=await session.add(raw,flush=True)
                result=add_summary(result,api,next((t for t,_ in updates if t),''),[n for _,n in updates])
        return result
    except SalviaError: raise GatewayError(502,'Salvia summarization failed.','salvia_error')
    except (ValueError, KeyError, IndexError, TypeError): raise GatewayError(502,'Upstream returned unsupported or invalid output.','upstream_error')
    finally:
        if session: await session.close()
        await response.aclose(); await client.aclose()

@app.post('/v1/messages')
async def messages_endpoint(request:Request): return await handle(request,'messages')
@app.post('/v1/chat/completions')
async def chat_endpoint(request:Request): return await handle(request,'chat')
@app.post('/v1/responses')
async def responses_endpoint(request:Request): return await handle(request,'responses')
