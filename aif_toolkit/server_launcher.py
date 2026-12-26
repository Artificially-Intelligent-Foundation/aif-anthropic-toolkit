"""Command-line launcher backend. Model files are cached outside the app bundle."""
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import uvicorn
from huggingface_hub import hf_hub_download


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def run():
    print('Downloading Salvia model from Hugging Face if needed...', flush=True)
    model = hf_hub_download(
        repo_id='Artificially-Intelligent-Foundation/aif-salvia',
        filename='gguf/aif-salvia-Q4_K_M.gguf',
        revision='3839dc48f858ad2af18646dc5dbc447dafece68d',
    )
    binary = Path(os.environ['AIF_LLAMA_SERVER'])
    port = free_port()
    key = secrets.token_urlsafe(32)
    os.environ['SALVIA_BASE_URL'] = f'http://127.0.0.1:{port}'
    os.environ['SALVIA_API_KEY'] = key
    print('Starting the Salvia runtime...', flush=True)
    child_env = {**os.environ, 'LLAMA_API_KEY': key}
    child_env.pop('UPSTREAM_API_KEY', None)
    child_env.pop('GATEWAY_API_KEY', None)
    child_env.pop('HF_TOKEN', None)
    child_env.pop('HUGGING_FACE_HUB_TOKEN', None)
    os.environ['AIF_CLI_RUNTIME'] = '1'
    process = subprocess.Popen(
        [str(binary), '-m', model, '--host', '127.0.0.1', '--port', str(port), '-c', '8192', '-np', '1'],
        env=child_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    def terminate(_signum, _frame):
        raise SystemExit(0)
    old_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError('Salvia runtime exited before it became ready.')
            try:
                if httpx.get(os.environ['SALVIA_BASE_URL']+'/health', timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('Salvia runtime did not start in time.')
        print('Loading Vanguard. Its model downloads on first use...', flush=True)
        from aif_toolkit.app import app
        port = int(os.environ.get('AIF_GATEWAY_PORT', '8097'))
        print(f'Starting API at http://127.0.0.1:{port}/v1', flush=True)
        uvicorn.run(app, host='127.0.0.1', port=port, log_level='warning', access_log=False)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()

if __name__ == '__main__':
    try:
        run()
    except KeyboardInterrupt:
        print('Stopped.', flush=True)
    except Exception as exc:
        print(f'Could not start: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
