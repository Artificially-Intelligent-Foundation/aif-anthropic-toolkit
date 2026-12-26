#!/usr/bin/env python3
"""AIF Anthropic Toolkit: install dependencies and start the local API server."""
import argparse
import base64
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

VERSION='0.2.0'
PYTHON_VERSION='3.12.16%2B20261215'
PYTHON_BASE='https://github.com/astral-sh/python-build-standalone/releases/download/20261215/'
LLAMA_BASE='https://github.com/ggml-org/llama.cpp/releases/download/b13714/'
TARGETS={
    ('Darwin','arm64'): ('macos-arm64','aarch64-apple-darwin','8f49cf65aeaf5f9e412ba809c8fd298bdd062e51995dcbe68fc566d70495ead4','macos-arm64','f5464a9d940358a7a8eb4dadb1eadcfd63af488b5f40b0dde49f20b4b6d64ca6'),
    ('Linux','x86_64'): ('linux-x86_64','x86_64-unknown-linux-gnu','bcf13b51a5db1de95ae4e72498c0d46f14dd79a7fee55b58cb7f4166687b9093','ubuntu-x64','bae7c0b5fb88203158e48c78875c14a8e80181492e216987e08e392c50e48add'),
    ('Linux','aarch64'): ('linux-aarch64','aarch64-unknown-linux-gnu','71bdb4f0109369e12e46517eaf12b0b665164afa7742845e7bca9344ae66e7ae','ubuntu-arm64','042a5bf1febbca3ef568189907f65a8f8ecd2c1933ff3bbc338d194934f061ce'),
}
PACKAGES=('fastapi==0.168.5','uvicorn==0.58.0','httpx==0.29.0','huggingface-hub==2.8.0','transformers==5.27.1','safetensors==0.8.0')


def select_target(system, machine):
    machine={'amd64':'x86_64','arm64':'aarch64' if system=='Linux' else 'arm64'}.get(machine.lower(),machine.lower())
    try: return TARGETS[(system,machine)]
    except KeyError: raise ValueError('Automatic installation supports Apple silicon macOS and Linux x86-64 or ARM64.')


def default_data_dir():
    if platform.system()=='Darwin': return Path.home()/'Library'/'Application Support'/'AIF Anthropic Toolkit'
    return Path(os.getenv('XDG_DATA_HOME') or Path.home()/'.local'/'share')/'aif-anthropic-toolkit'


def download(url, path, checksum):
    print('Downloading '+url.split('/')[-1], flush=True)
    digest=hashlib.sha256()
    request=urllib.request.Request(url,headers={'User-Agent':'AIF-Anthropic-Toolkit/'+VERSION})
    with urllib.request.urlopen(request,timeout=60) as response, open(path,'wb') as dest:
        while True:
            block=response.read(1024*1024)
            if not block: break
            dest.write(block); digest.update(block)
    if digest.hexdigest()!=checksum:
        raise RuntimeError('Runtime download failed its SHA-256 checksum.')


def unpack(archive, destination):
    root=destination.resolve()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            candidate=(root/member.name).resolve()
            if candidate!=root and root not in candidate.parents:
                raise RuntimeError('Runtime archive contains an unsafe path.')
            if member.issym() or member.islnk():
                target=(candidate.parent/member.linkname).resolve() if member.issym() else (root/member.linkname).resolve()
                if target!=root and root not in target.parents: raise RuntimeError('Runtime archive contains an unsafe link.')
            if member.isdev(): raise RuntimeError('Runtime archive contains a device file.')
        tar.extractall(destination)


def ensure_runtime(root,target):
    name, python_target, python_sha, llama_target, llama_sha=target
    root.mkdir(parents=True,exist_ok=True)
    python=root/'python'/'bin'/'python3'
    if not python.is_file():
        with tempfile.TemporaryDirectory(prefix='aif-python-',dir=root) as tmp:
            temp=Path(tmp); archive=temp/'runtime.tar.gz'
            download(PYTHON_BASE+'cpython-'+PYTHON_VERSION+'-'+python_target+'-install_only.tar.gz',archive,python_sha); unpack(archive,temp)
            if not (temp/'python'/'bin'/'python3').is_file(): raise RuntimeError('Python runtime is incomplete.')
            (temp/'python').rename(root/'python')
    marker=root/'dependencies-v1.ready'
    if not marker.is_file():
        print('Installing Python packages. This can take several minutes...',flush=True)
        if name.startswith('linux-'):
            subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input','--extra-index-url','https://download.pytorch.org/whl/cpu','torch==2.16.0+cpu'],check=True)
        else:
            subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input','torch==2.16.0'],check=True)
        subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input',*PACKAGES],check=True)
        subprocess.run([str(python),'-c','import fastapi,uvicorn,httpx,huggingface_hub,transformers,torch,safetensors'],check=True)
        marker.touch()
    llama_dir=root/'llama-b13714'
    llama=llama_dir/'llama-server'
    if not (root/'llama-runtime-v1.ready').is_file() or not llama.is_file():
        with tempfile.TemporaryDirectory(prefix='aif-llama-',dir=root) as tmp:
            temp=Path(tmp); archive=temp/'runtime.tar.gz'
            download(LLAMA_BASE+'llama-b13714-bin-'+llama_target+'.tar.gz',archive,llama_sha); unpack(archive,temp)
            extracted=temp/'llama-b13714'
            if not (extracted/'llama-server').is_file(): raise RuntimeError('llama.cpp runtime is incomplete.')
            if llama_dir.exists(): raise RuntimeError('The llama.cpp installation directory already exists but is incomplete: '+str(llama_dir))
            extracted.rename(llama_dir)
        (root/'llama-runtime-v1.ready').touch()
    return python,llama


def main():
    parser=argparse.ArgumentParser(description='Start the AIF Anthropic Toolkit API server. First launch downloads its runtimes and models.')
    parser.add_argument('--base-url',default=os.getenv('UPSTREAM_BASE_URL'),help='Upstream API base URL, e.g. https://provider.example/v1 (or UPSTREAM_BASE_URL).')
    parser.add_argument('--model',default=os.getenv('UPSTREAM_MODEL'),help='Upstream model name (or UPSTREAM_MODEL).')
    parser.add_argument('--upstream-api',choices=('chat','responses'),default=os.getenv('UPSTREAM_API','chat'),help='Upstream API type (default: chat).')
    parser.add_argument('--port',type=int,default=8097,help='Local gateway port (default: 8097).')
    parser.add_argument('--data-dir',type=Path,default=default_data_dir(),help='Directory for installed runtimes and cached models.')
    parser.add_argument('--license',action='store_true',help='Print the project license and exit.')
    parser.add_argument('--version',action='version',version='%(prog)s '+VERSION)
    args=parser.parse_args()
    if args.license:
        print(LICENSE_TEXT); return
    if not args.base_url or not args.model: parser.error('--base-url and --model are required (or set UPSTREAM_BASE_URL and UPSTREAM_MODEL).')
    url=urllib.parse.urlsplit(args.base_url)
    if url.scheme not in ('http','https') or not url.hostname: parser.error('--base-url must be an HTTP(S) URL.')
    if not 1<=args.port<=65535: parser.error('--port must be between 1 and 65535.')
    try: target=select_target(platform.system(),platform.machine())
    except ValueError as exc: parser.error(str(exc))
    if platform.system()=='Darwin':
        version=platform.mac_ver()[0].split('.')
        if version and version[0].isdigit() and int(version[0])<14: parser.error('Automatic installation requires macOS 14 or later.')
    if platform.system()=='Linux':
        libc,version=platform.libc_ver()
        minimum=(2,38) if target[0]=='linux-aarch64' else (2,34)
        minimum_text='.'.join(str(n) for n in minimum)
        if libc!='glibc' or not version: parser.error('Linux requires glibc '+minimum_text+' or later (musl is not supported).')
        try: libc_version=tuple(int(part) for part in version.split('.')[:2])
        except ValueError: parser.error('Could not determine the Linux glibc version.')
        if libc_version<minimum: parser.error('Linux requires glibc '+minimum_text+' or later for this architecture.')
    root=args.data_dir.expanduser().resolve(); root.mkdir(parents=True,exist_ok=True)
    for filename, text in (('LICENSE',LICENSE_TEXT),('CLAUDE.md',CLAUDE_POLICY)):
        destination=root/filename
        if not destination.exists(): destination.write_text(text,encoding='utf-8')
    python,llama=ensure_runtime(root/'runtimes'/target[0],target)
    source=root/('gateway-source-'+SOURCE_SHA+'.zip')
    data=base64.b64decode(SOURCE_B64)
    if hashlib.sha256(data).hexdigest()!=SOURCE_SHA: raise RuntimeError('Embedded gateway source failed its checksum.')
    if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
        temporary=root/(source.name+'.tmp'); temporary.write_bytes(data); os.replace(temporary,source)
    env=os.environ.copy()
    env.update({'UPSTREAM_BASE_URL':args.base_url,'UPSTREAM_MODEL':args.model,'UPSTREAM_API':args.upstream_api,'AIF_GATEWAY_PORT':str(args.port),'AIF_LLAMA_SERVER':str(llama),'HF_HOME':str(root/'models'),'PYTHONNOUSERSITE':'1','HF_HUB_DISABLE_XET':'1','PYTHONPATH':str(source)})
    if not env.get('GATEWAY_API_KEY'): print('Gateway authentication is off. Set GATEWAY_API_KEY to require a key.',flush=True)
    print('Starting the gateway...',flush=True)
    os.execve(str(python),[str(python),'-u','-m','aif_toolkit.server_launcher'],env)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped.',file=sys.stderr); sys.exit(130)
    except Exception as error: print('Startup failed: '+str(error),file=sys.stderr); sys.exit(1)
