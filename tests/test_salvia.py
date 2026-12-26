import asyncio
import httpx
import pytest
from aif_toolkit.salvia import SalviaSession,SalviaError

def test_session_separate_turns_and_strict_parsing():
    requests=[]
    def mock(request):
        import json
        requests.append(json.loads(request.content))
        text='<title>Plan</title><summary>First note.</summary>' if len(requests)==1 else '<summary>Second note.</summary>'
        return httpx.Response(200,json={'content':text})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as c:
            s=SalviaSession('question',c)
            assert await s.add('raw one',flush=True)==[('Plan','First note.')]
            assert await s.add('raw two',flush=True)==[('', 'Second note.')]
            assert requests[1]['prompt'].startswith(requests[0]['prompt'])
            assert requests[1]['cache_prompt'] is True
            assert 'raw one' in requests[1]['prompt'] and 'raw two' in requests[1]['prompt']
    asyncio.run(run())

def test_salvia_missing_summary_fails_closed():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req:httpx.Response(200,json={'content':'raw trace'}))) as c:
            s=SalviaSession('q',c)
            with pytest.raises(SalviaError): await s.add('raw',flush=True)
    asyncio.run(run())

def test_real_salvia_gateway_when_configured(monkeypatch):
    import os
    url=os.getenv('TEST_SALVIA_URL')
    if not url: pytest.skip('Set TEST_SALVIA_URL for a live Salvia smoke test.')
    import json
    from fastapi.testclient import TestClient
    import aif_toolkit.app as gateway
    monkeypatch.setenv('VANGUARD_DISABLED','1')
    monkeypatch.setenv('SALVIA_ENABLED','1')
    monkeypatch.setenv('SALVIA_BASE_URL',url)
    monkeypatch.delenv('GATEWAY_API_KEY',raising=False)
    async def upstream(messages,opts,model,stream):
        class C:
            async def aclose(self): pass
        events=[{'choices':[{'delta':{'reasoning_content':'First calculate twelve times three. Twelve plus twelve plus twelve is thirty-six.'},'finish_reason':None}]},{'choices':[{'delta':{'content':'36'},'finish_reason':None}]},{'choices':[{'delta':{},'finish_reason':'stop'}]}]
        response=httpx.Response(200,content=(''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode())
        return C(),response,'chat'
    monkeypatch.setattr(gateway,'upstream',upstream)
    with TestClient(gateway.app) as client:
        response=client.post('/v1/messages',json={'model':'m','max_tokens':50,'stream':True,'messages':[{'role':'user','content':'What is 12 times 3?'}]})
        assert response.status_code==200
        assert 'thinking_delta' in response.text and 'text_delta' in response.text
        assert 'Twelve plus twelve plus twelve' not in response.text
        assert 'event: error' not in response.text
