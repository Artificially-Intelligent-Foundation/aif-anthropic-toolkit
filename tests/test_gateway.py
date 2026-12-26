import json
import pytest
import httpx
from fastapi.testclient import TestClient
import aif_toolkit.app as gateway

class Classifier:
    def classify(self, text):
        if text == 'blocked': return {'triggered':['cyber']}
        return {'triggered':[]}

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('VANGUARD_DISABLED','1')
    monkeypatch.setenv('SALVIA_ENABLED','0')
    monkeypatch.setenv('GATEWAY_API_KEY','test-key')
    with TestClient(gateway.app, headers={'x-api-key':'test-key'}) as c:
        gateway.app.state.classifier=Classifier()
        yield c

@pytest.fixture
def upstream(monkeypatch):
    requests=[]
    async def fake(messages, opts, model, stream):
        requests.append((messages,opts,model,stream))
        class Client:
            async def aclose(self): pass
        if stream:
            chunks=[{'choices':[{'delta':{'reasoning_content':'SECRET'},'finish_reason':None}]}, {'choices':[{'delta':{'content':'Hi'},'finish_reason':None}]}, {'choices':[{'delta':{},'finish_reason':'stop'}]}]
            payload=''.join('data: '+json.dumps(x)+'\n\n' for x in chunks)+'data: [DONE]\n\n'
            response=httpx.Response(200,content=payload.encode())
        else:
            response=httpx.Response(200,json={'choices':[{'message':{'content':'Hi','reasoning_content':'SECRET'},'finish_reason':'stop'}],'usage':{'prompt_tokens':2,'completion_tokens':1}})
        return Client(),response,'chat'
    monkeypatch.setattr(gateway,'upstream',fake)
    return requests

@pytest.mark.parametrize('path,body',[('/v1/messages',{'model':'m','max_tokens':10,'messages':[{'role':'user','content':'hello'}]}),('/v1/chat/completions',{'model':'m','messages':[{'role':'user','content':'hello'}]}),('/v1/responses',{'model':'m','input':'hello'})])
@pytest.mark.parametrize('stream',[False,True])
def test_formats(client,upstream,path,body,stream):
    body['stream']=stream
    response=client.post(path,json=body)
    assert response.status_code==200, response.text
    assert 'Hi' in response.text
    assert 'SECRET' not in response.text
    if stream and path=='/v1/messages':
        assert 'event: message_start' in response.text and 'event: message_stop' in response.text
    if stream and path=='/v1/responses': assert 'event: response.completed' in response.text
    if stream and path=='/v1/chat/completions': assert '[DONE]' in response.text
    assert len(upstream)==1

def test_block_no_upstream(client,upstream):
    r=client.post('/v1/messages',json={'model':'m','max_tokens':10,'messages':[{'role':'user','content':'blocked'}]})
    assert r.status_code==400
    assert r.json()['error']['code']=='vanguard_blocked'
    assert upstream==[]

def test_unsupported_is_rejected(client,upstream):
    r=client.post('/v1/chat/completions',json={'model':'m','messages':[{'role':'user','content':'hello'}],'tools':[{'type':'web_search'}]})
    assert r.status_code==400 and upstream==[]

def test_bad_auth(client,upstream):
    r=client.post('/v1/messages',headers={'x-api-key':'bad'},json={})
    assert r.status_code==401 and r.json()['error']['type']=='authentication_error'

def test_responses_upstream_filters_reasoning():
    result=gateway.parse_complete({'status':'completed','output':[{'type':'reasoning','summary':[{'text':'SECRET'}]},{'type':'message','content':[{'type':'output_text','text':'Hello'}]}]},'responses')
    assert result[0]=='Hello'

def test_responses_upstream_payload(monkeypatch):
    assert gateway.normalize({'model':'m','input':'hi','max_output_tokens':10},'responses')[1]['max_tokens']==10

@pytest.mark.parametrize('api,body',[
 ('messages',{'model':'m','max_tokens':50,'messages':[{'role':'user','content':[{'type':'text','text':'Look'},{'type':'image','source':{'type':'base64','media_type':'image/png','data':'YWJj'}}]}],'tools':[{'name':'weather','input_schema':{'type':'object'}}], 'tool_choice':{'type':'tool','name':'weather'}}),
 ('chat',{'model':'m','messages':[{'role':'user','content':[{'type':'text','text':'Look'},{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}]}],'tools':[{'type':'function','function':{'name':'weather','parameters':{'type':'object'}}}], 'tool_choice':{'type':'function','function':{'name':'weather'}}}),
 ('responses',{'model':'m','input':[{'role':'user','content':[{'type':'input_text','text':'Look'},{'type':'input_image','image_url':'data:image/png;base64,YWJj'}]}],'tools':[{'type':'function','name':'weather','parameters':{'type':'object'}}], 'tool_choice':{'type':'function','name':'weather'}}),
])
def test_input_images_and_tools(api,body):
    from aif_toolkit.adapters import to_responses
    messages,opts=gateway.normalize(body,api)
    assert messages[0]['content'][1]['image_url']['url']=='data:image/png;base64,YWJj'
    assert opts['tools'][0]['function']['name']=='weather'
    assert opts['tool_choice']['function']['name']=='weather'
    items,converted=to_responses(messages,opts)
    assert items[0]['content'][1]['type']=='input_image'
    assert converted['tool_choice']=={'type':'function','name':'weather'}
    assert converted['tools'][0]['parameters']=={'type':'object'}

@pytest.mark.parametrize('api,history',[
 ('messages',[{'role':'user','content':'weather?'},{'role':'assistant','content':[{'type':'tool_use','id':'c1','name':'weather','input':{'city':'Paris'}}]},{'role':'user','content':[{'type':'tool_result','tool_use_id':'c1','content':'sunny'}]}]),
 ('chat',[{'role':'user','content':'weather?'},{'role':'assistant','content':None,'tool_calls':[{'id':'c1','type':'function','function':{'name':'weather','arguments':'{"city":"Paris"}'}}]},{'role':'tool','tool_call_id':'c1','content':'sunny'}]),
 ('responses',[{'role':'user','content':'weather?'},{'type':'function_call','call_id':'c1','name':'weather','arguments':'{"city":"Paris"}'},{'type':'function_call_output','call_id':'c1','output':'sunny'}])])
def test_tool_roundtrip_input(api,history):
    from aif_toolkit.adapters import to_responses
    body={'model':'m',('input' if api=='responses' else 'messages'):history}
    if api=='messages': body['max_tokens']=10
    messages,opts=gateway.normalize(body,api)
    assert messages[1]['tool_calls'][0]['id']=='c1'
    assert messages[2]=={'role':'tool','tool_call_id':'c1','content':'sunny'}
    items,_=to_responses(messages,opts)
    assert items[1]['type']=='function_call' and items[2]['type']=='function_call_output'

@pytest.mark.parametrize('api',['messages','chat','responses'])
@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('style',['chat','responses'])
def test_tool_outputs(client,monkeypatch,api,stream,style):
    async def fake(messages,opts,model,stream):
        class Client:
            async def aclose(self): pass
        call={'id':'call_1','type':'function','function':{'name':'weather','arguments':'{"city":"Paris"}'}}
        if style=='chat':
            if stream:
                events=[{'choices':[{'delta':{'tool_calls':[{'index':0,'id':'call_1','type':'function','function':{'name':'weather','arguments':'{"city":'}}]},'finish_reason':None}]},{'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':'"Paris"}'}}]},'finish_reason':'tool_calls'}]}]
                payload=''.join('data: '+json.dumps(x)+'\n\n' for x in events)+'data: [DONE]\n\n'
                response=httpx.Response(200,content=payload.encode())
            else: response=httpx.Response(200,json={'choices':[{'message':{'content':None,'tool_calls':[call]},'finish_reason':'tool_calls'}]})
        else:
            item={'type':'function_call','call_id':'call_1','name':'weather','arguments':'{"city":"Paris"}'}
            if stream:
                events=[{'type':'response.output_item.added','output_index':0,'item':{**item,'arguments':''}},{'type':'response.function_call_arguments.delta','output_index':0,'delta':'{"city":"Paris"}'},{'type':'response.completed','response':{'usage':{}}}]
                payload=''.join('data: '+json.dumps(x)+'\n\n' for x in events)
                response=httpx.Response(200,content=payload.encode())
            else: response=httpx.Response(200,json={'status':'completed','output':[item]})
        return Client(),response,style
    monkeypatch.setattr(gateway,'upstream',fake)
    path={'messages':'/v1/messages','chat':'/v1/chat/completions','responses':'/v1/responses'}[api]
    body={'model':'m','stream':stream, ('input' if api=='responses' else 'messages'): 'hello' if api=='responses' else [{'role':'user','content':'hello'}]}
    if api=='messages': body['max_tokens']=10
    r=client.post(path,json=body)
    assert r.status_code==200, r.text
    assert 'weather' in r.text and 'call_1' in r.text and 'Paris' in r.text
    if stream:
        assert 'event: error' not in r.text and '"type":"server_error"' not in r.text
        assert {'messages':'input_json_delta','chat':'tool_calls','responses':'response.function_call_arguments.done'}[api] in r.text
    elif api=='messages':
        assert r.json()['stop_reason']=='tool_use' and r.json()['content'][0]['input']=={'city':'Paris'}
    elif api=='chat': assert r.json()['choices'][0]['finish_reason']=='tool_calls'
    else: assert r.json()['output'][0]['type']=='function_call'

def test_image_text_is_screened(client,upstream):
    r=client.post('/v1/messages',json={'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'url','url':'https://example.com/a.png'}},{'type':'text','text':'blocked'}]}]})
    assert r.status_code==400 and upstream==[]

def test_parallel_tool_calls_are_preserved():
    calls=[{'id':f'c{i}','type':'function','function':{'name':'f','arguments':'{}'}} for i in range(2)]
    result=gateway.format_result('messages','m','', 'tool_calls',0,0,'msg_x',calls)
    assert [b['id'] for b in result['content']]==['c0','c1']
    assert result['stop_reason']=='tool_use'

def test_file_id_image_rejected():
    with pytest.raises(gateway.GatewayError):
        gateway.normalize({'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'file','file_id':'x'}}]}]},'messages')

@pytest.mark.parametrize('api',['messages','chat','responses'])
@pytest.mark.parametrize('stream',[False,True])
def test_salvia_summary_never_emits_raw(client,monkeypatch,api,stream):
    monkeypatch.setenv('SALVIA_ENABLED','1')
    class FakeSession:
        def __init__(self,question): self.question=question; self.pending=''
        async def add(self,text,flush=False):
            self.pending+=text
            if flush and self.pending:
                self.pending=''; return [('A title','A safe summary.')]
            return []
        async def close(self): pass
    monkeypatch.setattr(gateway,'SalviaSession',FakeSession)
    async def fake(messages,opts,model,stream):
        class Client:
            async def aclose(self): pass
        if stream:
            events=[{'choices':[{'delta':{'reasoning_content':'SECRET TRACE'},'finish_reason':None}]},{'choices':[{'delta':{'content':'answer'},'finish_reason':None}]},{'choices':[{'delta':{},'finish_reason':'stop'}]}]
            response=httpx.Response(200,content=(''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode())
        else: response=httpx.Response(200,json={'choices':[{'message':{'reasoning_content':'SECRET TRACE','content':'answer'},'finish_reason':'stop'}]})
        return Client(),response,'chat'
    monkeypatch.setattr(gateway,'upstream',fake)
    path={'messages':'/v1/messages','chat':'/v1/chat/completions','responses':'/v1/responses'}[api]
    body={'model':'m','stream':stream,('input' if api=='responses' else 'messages'):'hello' if api=='responses' else [{'role':'user','content':'hello'}]}
    if api=='messages': body['max_tokens']=10
    r=client.post(path,json=body)
    assert r.status_code==200 and 'SECRET TRACE' not in r.text
    assert 'A safe summary.' in r.text and 'answer' in r.text
    if stream: assert r.text.index('A safe summary.') < r.text.index('answer')
    if api=='messages': assert 'thinking' in r.text
    if api=='responses': assert 'reasoning' in r.text
    if api=='chat': assert 'reasoning_content' in r.text

def test_salvia_disabled_explicit_summary_returns_error(client,upstream):
    r=client.post('/v1/chat/completions',json={'model':'m','reasoning_mode':'summary','messages':[{'role':'user','content':'hi'}]})
    assert r.status_code==503 and upstream==[]

@pytest.mark.parametrize('api',['messages','chat','responses'])
def test_salvia_failure_never_leaks_reasoning(client,monkeypatch,api):
    monkeypatch.setenv('SALVIA_ENABLED','1')
    class Broken:
        def __init__(self,question): pass
        async def add(self,*args,**kwargs): raise gateway.SalviaError('secret')
        async def close(self): pass
    monkeypatch.setattr(gateway,'SalviaSession',Broken)
    async def fake(messages,opts,model,stream):
        class Client:
            async def aclose(self): pass
        return Client(),httpx.Response(200,json={'choices':[{'message':{'reasoning_content':'SECRET','content':'answer'},'finish_reason':'stop'}]}),'chat'
    monkeypatch.setattr(gateway,'upstream',fake)
    body={'model':'m',('input' if api=='responses' else 'messages'):'hi' if api=='responses' else [{'role':'user','content':'hi'}]}
    if api=='messages': body['max_tokens']=10
    r=client.post({'messages':'/v1/messages','chat':'/v1/chat/completions','responses':'/v1/responses'}[api],json=body)
    assert r.status_code==502 and 'SECRET' not in r.text

def test_anthropic_prior_gateway_thinking_is_not_forwarded():
    messages,_=gateway.normalize({'model':'m','max_tokens':10,'messages':[{'role':'user','content':'hi'},{'role':'assistant','content':[{'type':'thinking','thinking':'summary','signature':''},{'type':'text','text':'answer'}]},{'role':'user','content':'next'}]},'messages')
    assert 'summary' not in json.dumps(messages) and messages[1]['content'][0]['text']=='answer'

def test_reasoning_off_does_not_contact_salvia(client,upstream,monkeypatch):
    monkeypatch.setenv('SALVIA_ENABLED','1')
    def fail(question): raise AssertionError('must not start Salvia')
    monkeypatch.setattr(gateway,'SalviaSession',fail)
    r=client.post('/v1/chat/completions',json={'model':'m','reasoning_mode':'off','messages':[{'role':'user','content':'hello'}]})
    assert r.status_code==200 and 'SECRET' not in r.text

def test_responses_upstream_reasoning_extraction():
    data={'output':[{'type':'reasoning','content':[{'type':'reasoning_text','text':'private'}]},{'type':'message','content':[{'type':'output_text','text':'answer'}]}]}
    assert gateway.raw_reasoning(data,'responses')=='private'
    assert gateway.parse_complete(data,'responses')[0]=='answer'

@pytest.mark.parametrize('api',['messages','chat','responses'])
def test_streaming_salvia_error_is_safe(client,monkeypatch,api):
    monkeypatch.setenv('SALVIA_ENABLED','1')
    class Broken:
        def __init__(self,question): pass
        async def add(self,*args,**kwargs): raise gateway.SalviaError('SECRET ERROR')
        async def close(self): pass
    monkeypatch.setattr(gateway,'SalviaSession',Broken)
    async def fake(messages,opts,model,stream):
        class Client:
            async def aclose(self): pass
        events=[{'choices':[{'delta':{'reasoning_content':'SECRET TRACE'},'finish_reason':None}]},{'choices':[{'delta':{'content':'answer'},'finish_reason':None}]}]
        return Client(),httpx.Response(200,content=(''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode()),'chat'
    monkeypatch.setattr(gateway,'upstream',fake)
    body={'model':'m','stream':True,('input' if api=='responses' else 'messages'):'hi' if api=='responses' else [{'role':'user','content':'hi'}]}
    if api=='messages': body['max_tokens']=10
    r=client.post({'messages':'/v1/messages','chat':'/v1/chat/completions','responses':'/v1/responses'}[api],json=body)
    assert r.status_code==200 and 'SECRET' not in r.text
    assert ('event: error' in r.text) if api=='messages' else ('gateway_error' in r.text)
