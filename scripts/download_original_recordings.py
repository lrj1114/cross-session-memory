"""Download complete sensor recordings and verify with rsync checksums.

Uses an SSH control connection or the local private askpass helper. Existing derived RGB-D and
mapping results are never replaced. No source or local file is deleted.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
REMOTE_SCAN = r'''
import json, os, stat, sys
cfg=json.load(sys.stdin)
out={"root":cfg["root"],"sessions":[],
     "scope":"All top-level recording files and complete lidar/logs directories; unrelated processing directories excluded"}
for sid in cfg["sessions"]:
    base=os.path.join(cfg["root"],sid)
    if not os.path.isdir(base):
        raise RuntimeError("Missing recording: "+base)
    entries=[]
    def fail(error):
        raise error
    paths=[]
    excluded=[]
    for top in sorted(os.scandir(base),key=lambda e:e.name):
        if top.is_dir(follow_symlinks=False):
            if top.name not in ("lidar","logs"):
                excluded.append(top.name)
                continue
            for parent, dirs, files in os.walk(top.path,onerror=fail,followlinks=False):
                paths.extend(os.path.join(parent,n) for n in dirs+files)
        else:
            paths.append(top.path)
    for p in sorted(paths):
            st=os.lstat(p)
            if stat.S_ISREG(st.st_mode):
                item={"path":os.path.relpath(p,base),"type":"file",
                      "bytes":st.st_size,"mtime_ns":st.st_mtime_ns}
            elif stat.S_ISLNK(st.st_mode):
                raise RuntimeError("Source symlink requires review: "+p)
            elif stat.S_ISDIR(st.st_mode):
                continue
            else:
                raise RuntimeError("Unsupported source entry: "+p)
            entries.append(item)
    out["sessions"].append({"session":sid,"files":sorted(entries,key=lambda x:x["path"]),
                            "excluded_processing_directories":excluded})
print(json.dumps(out))
'''


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='baorui@10.208.40.14')
    parser.add_argument('--port', type=int, default=2222)
    parser.add_argument('--socket', default='/home/jialianzheng/.ssh/daaam-batch.sock')
    parser.add_argument('--source', default='/mnt/raid5-01/baorui/g1/demo-l3')
    parser.add_argument('--destination', type=Path,
                        default=Path('/nvme/jialianzheng/original-recordings'))
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    inventory_path = PROJECT/'daaam-runtime/all-sessions-20261106/remote-inventory.json'
    previous = json.loads(inventory_path.read_text())
    sessions = sorted(s['session'] for s in previous['sessions'])
    if len(sessions) != 26 or any(len(s) != 15 or s[8] != '_' or
                                  not s.replace('_', '').isdigit() for s in sessions):
        parser.error('Expected the known list of 26 recording IDs')
    destination = args.destination.expanduser().resolve()
    audit = PROJECT/'artifacts/original-recordings-download'
    audit.mkdir(parents=True, exist_ok=True)
    status = dict(stage='connecting', destination=str(destination),
                  source=args.host+':'+args.source, verified_sessions=[],
                  verification='independent rsync checksum dry-run after each transfer',
                  source_deleted=False, temporary_bag_cleanup=False)

    def publish(stage):
        status.update(stage=stage, updated_at=datetime.datetime.now(
            datetime.timezone.utc).isoformat())
        write_json(audit/'status.json', status)

    helper = Path.home()/'.config/park-memory/ssh-askpass'
    password_file = helper.with_name('remote-password')
    saved_auth = helper.is_file() and password_file.is_file()
    if saved_auth:
        if password_file.stat().st_mode & 0o077:
            parser.error('Saved password must be readable only by its owner')
        os.environ.update(SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE='force',
                          DISPLAY='park-memory-download')
    ssh = ['ssh', '-S', args.socket, '-p', str(args.port),
           '-o', 'BatchMode=no' if saved_auth else 'BatchMode=yes',
           '-o', 'StrictHostKeyChecking=yes', '-o', 'NumberOfPasswordPrompts=1',
           '-o', 'ControlMaster=auto', '-o', 'ControlPersist=600',
           '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
           '-o', 'ConnectTimeout=20']
    transport = shlex.join(ssh)

    def scan():
        proc = subprocess.run(ssh+[args.host, 'python3 -c '+shlex.quote(REMOTE_SCAN)],
                              input=json.dumps(dict(root=args.source, sessions=sessions)),
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=300)
        if proc.returncode:
            raise RuntimeError('Remote inventory failed: '+proc.stderr.strip())
        return json.loads(proc.stdout)

    try:
        publish('connecting')
        manifest = scan()
        write_json(audit/'source-manifest.json', manifest)
        required = sum(f['bytes'] for s in manifest['sessions'] for f in s['files'])
        status['source_bytes'] = required
        status['source_files'] = sum(len(s['files']) for s in manifest['sessions'])
        if args.inventory_only:
            publish('inventory_only')
            return
        destination.mkdir(parents=True, exist_ok=True)
        # Existing partial files are already consuming destination space.
        existing = 0
        for session in manifest['sessions']:
            for entry in session['files']:
                p = destination/session['session']/entry['path']
                if p.is_symlink():
                    raise RuntimeError('Destination file is a symlink: '+str(p))
                if p.is_file():
                    existing += min(p.stat().st_size, entry['bytes'])
        remaining = max(0, required-existing)
        free = shutil.disk_usage(destination).free
        status.update(free_bytes_at_start=free, estimated_remaining_bytes=remaining)
        if free < remaining + max(20*10**9, required//20):
            raise RuntimeError('Insufficient free space including reserve')
        for session in manifest['sessions']:
            sid = session['session']
            status['current_session'] = sid
            publish('transferring')
            local = destination/sid
            local.mkdir(exist_ok=True)
            file_list = audit/(sid+'-files.txt')
            file_list.write_text(''.join(entry['path']+'\n' for entry in session['files']))
            remote = args.host+':'+args.source.rstrip('/')+'/'+sid+'/'
            command = ['rsync', '-ar', '--partial', '--checksum',
                       '--files-from='+str(file_list),
                       '--protect-args', '--info=progress2', '-e', transport,
                       remote, str(local)+'/']
            with (audit/(sid+'-transfer.log')).open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            publish('verifying_checksums')
            # No timestamps/permissions in this comparison: report content,
            # missing files and link differences independently of metadata.
            verify = ['rsync', '-rlnc', '--itemize-changes', '--out-format=%i %n',
                      '--files-from='+str(file_list),
                      '--protect-args', '-e', transport, remote, str(local)+'/']
            result = subprocess.run(verify, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, check=True)
            (audit/(sid+'-verification.log')).write_text(result.stdout+result.stderr)
            if result.stdout.strip():
                raise RuntimeError('Checksum or missing-file differences: '+sid)
            for entry in session['files']:
                p = local/entry['path']
                if not p.is_file() or p.stat().st_size != entry['bytes']:
                    raise RuntimeError('Manifest size mismatch: '+str(p))
            status['verified_sessions'].append(sid)
            publish('session_verified')
        if scan() != manifest:
            raise RuntimeError('Remote source changed during transfer; rerun to reconcile')
        status.pop('current_session', None)
        publish('complete')
    except Exception as error:
        status['error'] = str(error)
        publish('failed')
        print(str(error), file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
