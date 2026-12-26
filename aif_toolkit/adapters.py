"""Translate the supported multimodal and client-function subset to/from chat format."""
import json
from copy import deepcopy
from .errors import GatewayError

def invalid(message): raise GatewayError(400, message)

def content_parts(content, api):
    if isinstance(content, str): return content
    if not isinstance(content, list): invalid('Message content must be text or a content block array.')
    result=[]
    for block in content:
        if not isinstance(block,dict): invalid('Invalid content block.')
        kind=block.get('type')
        if kind in ('text','input_text','output_text') and isinstance(block.get('text'),str):
            result.append({'type':'text','text':block['text']})
        elif kind in ('image','image_url','input_image'):
            if kind=='image':
                source=block.get('source') or {}
                if source.get('type')=='base64' and source.get('media_type') in ('image/jpeg','image/png','image/gif','image/webp') and isinstance(source.get('data'),str):
                    url='data:'+source['media_type']+';base64,'+source['data']
                elif source.get('type')=='url' and isinstance(source.get('url'),str): url=source['url']
                else: invalid('Unsupported image source; use a URL or base64 image.')
                image={'url':url}
            elif kind=='image_url':
                image=block.get('image_url')
                if isinstance(image,str): image={'url':image}
            else: image={'url':block.get('image_url'), **({'detail':block['detail']} if 'detail' in block else {})}
            if not isinstance(image,dict) or not isinstance(image.get('url'),str) or not image['url'].startswith(('https://','http://','data:image/')): invalid('Invalid image URL.')
            result.append({'type':'image_url','image_url':image})
        else: invalid('Unsupported content block: '+str(kind))
    return result

def to_chat_messages(inp, api):
    if api=='responses' and isinstance(inp,str): inp=[{'role':'user','content':inp}]
    if not isinstance(inp,list) or not inp: invalid('A non-empty messages or input list is required.')
    messages=[]
    for m in inp:
        if not isinstance(m,dict): invalid('Invalid message or input item.')
        itemtype=m.get('type','message')
        if api=='responses' and itemtype=='function_call':
            if not all(isinstance(m.get(k),str) for k in ('call_id','name','arguments')): invalid('Invalid function call item.')
            messages.append({'role':'assistant','content':None,'tool_calls':[{'id':m['call_id'],'type':'function','function':{'name':m['name'],'arguments':m['arguments']}}]}); continue
        if api=='responses' and itemtype=='function_call_output':
            if not isinstance(m.get('call_id'),str) or not isinstance(m.get('output'),str): invalid('Function call outputs must have a call_id and text output.')
            messages.append({'role':'tool','tool_call_id':m['call_id'],'content':m['output']}); continue
        role=m.get('role')
        if itemtype!='message' or role not in (('user','assistant') if api=='messages' else ('user','assistant','system','developer','tool')): invalid('Unsupported message role or item type.')
        if api=='chat' and role=='tool':
            if not isinstance(m.get('tool_call_id'),str) or not isinstance(m.get('content'),str): invalid('Invalid tool result.')
            messages.append({'role':'tool','tool_call_id':m['tool_call_id'],'content':m['content']}); continue
        content=m.get('content')
        if api=='messages' and isinstance(content,list):
            ordinary=[]; calls=[]
            def flush():
                if ordinary or calls:
                    obj={'role':role,'content':content_parts(ordinary,api) if ordinary else None}
                    if calls: obj['tool_calls']=calls.copy()
                    messages.append(obj); ordinary.clear(); calls.clear()
            for b in content:
                if not isinstance(b,dict): invalid('Invalid content block.')
                if b.get('type') in ('thinking','redacted_thinking') and role=='assistant':
                    continue  # Gateway thinking blocks are display-only and are not forwarded.
                if b.get('type')=='tool_use':
                    if role!='assistant' or not isinstance(b.get('id'),str) or not isinstance(b.get('name'),str) or not isinstance(b.get('input'),dict): invalid('Invalid tool_use block.')
                    calls.append({'id':b['id'],'type':'function','function':{'name':b['name'],'arguments':json.dumps(b['input'],separators=(',',':'))}})
                elif b.get('type')=='tool_result':
                    if role!='user' or not isinstance(b.get('tool_use_id'),str): invalid('Invalid tool_result block.')
                    flush()
                    value=b.get('content','')
                    if isinstance(value,list):
                        parts=content_parts(value,api)
                        if any(p['type']!='text' for p in parts): invalid('Image tool results are not supported.')
                        value=''.join(p['text'] for p in parts)
                    if not isinstance(value,str): invalid('Tool result content must be text.')
                    if b.get('is_error'): value='Error: '+value
                    messages.append({'role':'tool','tool_call_id':b['tool_use_id'],'content':value})
                else: ordinary.append(b)
            flush(); continue
        if api=='chat' and m.get('tool_calls'):
            if role!='assistant' or not isinstance(m['tool_calls'],list): invalid('Invalid tool calls.')
            calls=[]
            for c in m['tool_calls']:
                if not isinstance(c,dict) or c.get('type')!='function' or not isinstance(c.get('id'),str) or not isinstance(c.get('function'),dict) or not all(isinstance(c['function'].get(k),str) for k in ('name','arguments')): invalid('Only function tool calls are supported.')
                calls.append(deepcopy(c))
            messages.append({'role':role,'content':content_parts(content,api) if content is not None else None,'tool_calls':calls}); continue
        messages.append({'role':role,'content':content_parts(content,api)})
    return messages

def tools_to_chat(tools, api):
    if not isinstance(tools,list): invalid('tools must be a list.')
    result=[]
    for t in tools:
        if not isinstance(t,dict): invalid('Invalid tool definition.')
        if api=='messages':
            if t.get('type') not in (None,'custom') or set(t)-{'name','description','input_schema','type','strict'}: invalid('Only client-defined function tools are supported.')
            f={'name':t.get('name'),'parameters':t.get('input_schema')}
            if 'description' in t: f['description']=t['description']
            if 'strict' in t: f['strict']=t['strict']
        elif api=='chat':
            if t.get('type')!='function' or not isinstance(t.get('function'),dict): invalid('Only function tools are supported.')
            f=deepcopy(t['function'])
        else:
            if t.get('type')!='function': invalid('Only function tools are supported.')
            f={k:v for k,v in t.items() if k!='type'}
        if not isinstance(f.get('name'),str) or not isinstance(f.get('parameters'),dict): invalid('Function tools require name and JSON schema parameters.')
        result.append({'type':'function','function':f})
    return result

def tool_choice_to_chat(choice, api):
    if api=='messages':
        if not isinstance(choice,dict): invalid('Invalid Anthropic tool_choice.')
        typ=choice.get('type')
        if typ in ('auto','any','none'): out={'auto':'auto','any':'required','none':'none'}[typ]
        elif typ=='tool' and isinstance(choice.get('name'),str): out={'type':'function','function':{'name':choice['name']}}
        else: invalid('Unsupported tool_choice.')
        return out, not choice.get('disable_parallel_tool_use',False)
    if isinstance(choice,str) and choice in ('none','auto','required'): return choice,None
    if isinstance(choice,dict) and choice.get('type')=='function':
        name=choice.get('name') if api=='responses' else (choice.get('function') or {}).get('name')
        if isinstance(name,str): return {'type':'function','function':{'name':name}},None
    invalid('Unsupported tool_choice.')

def to_responses(messages,opts):
    items=[]
    for m in messages:
        role=m['role']
        if role=='tool': items.append({'type':'function_call_output','call_id':m['tool_call_id'],'output':m['content']}); continue
        content=m.get('content')
        if content is not None:
            if isinstance(content,str): converted=content
            else:
                converted=[]
                for p in content:
                    if p['type']=='text': converted.append({'type':'output_text' if role=='assistant' else 'input_text','text':p['text']})
                    else:
                        if role!='user': invalid('Images are only supported in user messages.')
                        converted.append({'type':'input_image','image_url':p['image_url']['url'],**({'detail':p['image_url']['detail']} if 'detail' in p['image_url'] else {})})
            items.append({'role':role,'content':converted})
        for c in m.get('tool_calls',[]): items.append({'type':'function_call','call_id':c['id'],'name':c['function']['name'],'arguments':c['function']['arguments']})
    o={}
    for k,v in opts.items():
        if k=='stop': invalid('Stop sequences are not supported with a Responses upstream.')
        if k=='tools': o[k]=[{'type':'function',**t['function']} for t in v]
        elif k=='tool_choice' and isinstance(v,dict): o[k]={'type':'function','name':v['function']['name']}
        else: o['max_output_tokens' if k=='max_tokens' else k]=v
    return items,o

def visible_text(content):
    if isinstance(content,str): return content
    if isinstance(content,list): return '\n'.join(p['text'] for p in content if p.get('type')=='text')
    return ''
