"""Build a single-file launcher containing the gateway's own source."""
import base64
import hashlib
import io
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted((root/'aif_toolkit').glob('*.py')):
        archive.writestr(str(path.relative_to(root)),path.read_bytes())
data=buffer.getvalue()
template=(root/'packaging'/'launcher.py').read_text()
# Place constants before the __main__ call.
marker="if __name__=='__main__':"
text=template.replace(marker,"SOURCE_SHA="+repr(hashlib.sha256(data).hexdigest())+"\nSOURCE_B64="+repr(base64.b64encode(data).decode())+"\nLICENSE_TEXT="+repr((root/'LICENSE').read_text())+"\nCLAUDE_POLICY="+repr((root/'CLAUDE.md').read_text())+"\n\n"+marker)
out=root/'aif_toolkit_cli.py'
out.write_text(text)
out.chmod(0o755)
print('Built',out)
