"""Install the reviewed, minimal /online proxy into the existing local portal.

The caller chooses the two external paths explicitly. Backups are retained in
the project artifact directory. This script does not stop or start any service.
"""
from pathlib import Path
import argparse
import ast
import shutil


def install(server, guide, backup):
    server, guide, backup = Path(server), Path(guide), Path(backup)
    backup.mkdir(parents=True, exist_ok=True)
    original = server.read_text()
    code = original
    if 'relay as online_relay' not in original:
        code = original.replace('from pathlib import Path\n', 'from pathlib import Path\nimport sys\nsys.path.insert(0, '+repr(str(Path(__file__).resolve().parents[1]/'src'))+')\nfrom park_memory.online_proxy import relay as online_relay\n', 1)
        for method in ('GET', 'POST'):
            pattern = '  def do_'+method+'(self):\n'
            if pattern not in code:
                raise ValueError('existing HTTP service layout changed: '+method)
            code = code.replace(pattern, pattern+"   if self.path.startswith('/online/') or self.path=='/online':return online_relay(self)\n", 1)
    if 'class Handler(BaseHTTPRequestHandler):' in code:
        code = code.replace('from park_memory.online_proxy import relay as online_relay',
                            'from park_memory.online_proxy import ForwardedRequestHandler, relay as online_relay')
        code = code.replace('class Handler(BaseHTTPRequestHandler):',
                            'class Handler(ForwardedRequestHandler):', 1)
    elif 'class Handler(ForwardedRequestHandler):' not in code:
        raise ValueError('existing HTTP handler layout changed')
    ast.parse(code)
    if code != original:
        if not (backup/server.name).exists():
            shutil.copy2(server, backup/server.name)
        server.write_text(code)
    target = guide/'index.html'
    if not (backup/'index.html').exists():
        shutil.copy2(target, backup/'index.html')
    shutil.copy2(Path(__file__).resolve().parents[1]/'src/park_memory/portal.html', target)
    return {'server': str(server), 'portal': str(target), 'backup': str(backup)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--guide', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    print(install(args.server, args.guide, args.backup))
