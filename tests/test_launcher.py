import importlib.util
import io
import subprocess
import sys
import tarfile
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('launcher',ROOT/'packaging'/'launcher.py')
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

def test_help_does_not_install(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'aif_toolkit_cli.py'),'--help'],capture_output=True,text=True,check=True)
    assert '--base-url' in result.stdout and '--data-dir' in result.stdout
    assert not list(tmp_path.iterdir())

def test_archive_rejects_path_traversal(tmp_path):
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        info=tarfile.TarInfo('../escape'); info.size=1
        tar.addfile(info,io.BytesIO(b'x'))
    dest=tmp_path/'dest'; dest.mkdir()
    with pytest.raises(RuntimeError): launcher.unpack(archive,dest)
    assert not (tmp_path/'escape').exists()

def test_archive_rejects_escape_symlink(tmp_path):
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        info=tarfile.TarInfo('bad'); info.type=tarfile.SYMTYPE; info.linkname='../../escape'; tar.addfile(info)
    dest=tmp_path/'dest'; dest.mkdir()
    with pytest.raises(RuntimeError): launcher.unpack(archive,dest)

@pytest.mark.parametrize('system,machine,expected',[
    ('Darwin','arm64','macos-arm64'), ('Linux','x86_64','linux-x86_64'),
    ('Linux','AMD64','linux-x86_64'), ('Linux','aarch64','linux-aarch64'),
    ('Linux','arm64','linux-aarch64')])
def test_runtime_target_selection(system,machine,expected):
    target=launcher.select_target(system,machine)
    assert target[0]==expected
    assert len(target[2])==64 and len(target[4])==64

def test_unsupported_platform_rejected():
    with pytest.raises(ValueError): launcher.select_target('Windows','AMD64')
