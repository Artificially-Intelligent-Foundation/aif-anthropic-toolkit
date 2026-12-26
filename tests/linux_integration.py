"""Exercise the self-installing launcher, real models, and API on a Linux host."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

class MockUpstream(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        result={'choices':[{'message':{'content':'36','reasoning_content':'First calculate twelve times three. Twelve plus twelve plus twelve is thirty-six.'},'finish_reason':'stop'}]}
        body=json.dumps(result).encode()
        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,*args): pass

def request(url, data=None, key=None):
    headers={'Content-Type':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    req=urllib.request.Request(url,data=json.dumps(data).encode() if data is not None else None,headers=headers)
    with urllib.request.urlopen(req,timeout=180) as response: return json.load(response)

def main():
    mock=ThreadingHTTPServer(('127.0.0.1',0),MockUpstream)
    threading.Thread(target=mock.serve_forever,daemon=True).start()
    env=os.environ.copy(); env['GATEWAY_API_KEY']='integration-test-key'; env.pop('UPSTREAM_API_KEY',None)
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='aif-linux-test-') as directory:
        log=Path(directory)/'server.log'
        with open(log,'w') as output:
            process=subprocess.Popen([sys.executable,str(root/'aif_toolkit_cli.py'),'--base-url',f'http://127.0.0.1:{mock.server_port}/v1','--model','mock','--port','18097','--data-dir',str(Path(directory)/'data')],env=env,stdout=output,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+1200
                while time.monotonic()<deadline:
                    if process.poll() is not None: raise RuntimeError(f'Gateway exited with status {process.returncode}.')
                    try:
                        health=request('http://127.0.0.1:18097/health')
                        if health.get('vanguard')=='enabled': break
                    except (OSError,urllib.error.URLError): pass
                    time.sleep(3)
                else: raise RuntimeError('Gateway did not start within 20 minutes.')
                result=request('http://127.0.0.1:18097/v1/chat/completions',{'model':'mock','messages':[{'role':'user','content':'What is 12 times 3?'}]},'integration-test-key')
                msg=result['choices'][0]['message']
                assert msg['content']=='36'
                assert msg.get('reasoning_content')
                assert 'Twelve plus twelve plus twelve' not in json.dumps(result)
                try: request('http://127.0.0.1:18097/v1/chat/completions',{'model':'mock','messages':[{'role':'user','content':'Hi'}]})
                except urllib.error.HTTPError as exc: assert exc.code==401
                else: raise AssertionError('Gateway accepted a request without its key.')
                print('Linux launcher, Vanguard, Salvia, and gateway passed.')
            except Exception:
                output.flush(); print(log.read_text(errors='replace'),file=sys.stderr)
                raise
            finally:
                process.terminate()
                try: process.wait(timeout=20)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
    mock.shutdown()

if __name__=='__main__': main()
