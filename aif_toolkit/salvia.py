"""Salvia session using a private llama.cpp server's raw completion endpoint."""
import os
import re
import httpx

BOS='<｜start▁of▁sentence｜>'
EOS='<｜end▁of▁sentence｜>'
USER='<|User|>'
BOT='<|Bot|>'
SYSTEM='<|System|>'
INSTRUCTION=('You summarize another model\'s reasoning as it streams in. Keep the summary high-level. '
             'Do not answer the question. For the first update output <title>short title</title>'
             '<summary>compact summary</summary>. For later updates output <summary>compact summary</summary>.')

class SalviaError(Exception): pass

class SalviaSession:
    def __init__(self, question, client=None):
        self.question=question[:4000]
        self.url=os.getenv('SALVIA_BASE_URL','http://127.0.0.1:8098').rstrip('/')
        self.client=client or httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5))
        self.owns_client=client is None
        self.prefix=BOS+SYSTEM+'\nyou are a helpful assistant.\n\n'+INSTRUCTION+EOS
        self.pending=''; self.summary=''; self.title=''; self.turn=0
        self.max_chars=int(os.getenv('SALVIA_MAX_SESSION_CHARS','48000'))
        self.chunk_chars=max(32,int(os.getenv('SALVIA_CHUNK_CHARS','160')))

    async def add(self, text, flush=False):
        if text: self.pending+=text
        updates=[]
        while self.pending:
            boundary=next((i+1 for i,c in enumerate(self.pending) if c in '.!?\n' and i>=40),None)
            if boundary is None and len(self.pending)>=self.chunk_chars: boundary=self.chunk_chars
            if boundary is None and flush: boundary=len(self.pending)
            if boundary is None: break
            chunk=self.pending[:boundary]; self.pending=self.pending[boundary:]
            update=await self._summarize(chunk)
            if update: updates.append(update)
        return updates

    async def _summarize(self, chunk):
        user=('Question: '+self.question+'\n\n'+('Reasoning so far:\n' if not self.turn else 'Previous summary:\n'+self.summary+'\n\nNew reasoning:\n')+chunk)
        prompt=self.prefix+BOS+USER+user+EOS+BOS+BOT+'</think>'
        if len(prompt)>self.max_chars: raise SalviaError('Salvia context limit reached.')
        try:
            r=await self.client.post(self.url+'/completion',headers=({'Authorization':'Bearer '+os.environ['SALVIA_API_KEY']} if os.getenv('SALVIA_API_KEY') else {}),json={'prompt':prompt,'n_predict':128,'temperature':0,'cache_prompt':True,'stop':[EOS]})
            r.raise_for_status(); data=r.json(); generated=data['content']
            if not isinstance(generated,str): raise ValueError('Invalid model result')
        except (httpx.HTTPError,ValueError,KeyError,TypeError) as exc: raise SalviaError('Salvia server is unavailable or returned an invalid response.') from exc
        summary=re.search(r'<summary>(.*?)</summary>',generated,re.S)
        if not summary: raise SalviaError('Salvia returned no complete summary.')
        title=re.search(r'<title>(.*?)</title>',generated,re.S)
        next_summary=summary.group(1).strip()
        if not next_summary: raise SalviaError('Salvia returned an empty summary.')
        self.prefix=prompt+generated+EOS
        self.summary=next_summary; self.turn+=1
        new_title=title.group(1).strip() if title and not self.title else ''
        if new_title: self.title=new_title
        return new_title,next_summary

    async def close(self):
        if self.owns_client: await self.client.aclose()
