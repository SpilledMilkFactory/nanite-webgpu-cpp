#!/usr/bin/env python3
"""CPU CLI publication and malformed input controls; own scratch only."""
import pathlib,subprocess,sys,tempfile
exe=pathlib.Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix='nanite-cpu-cli-') as owned:
 root=pathlib.Path(owned);artifact=root/'input.vgc';pages=root/'out.vgpages'
 def run(*args,ok=True):
  p=subprocess.run([str(exe),*map(str,args)],capture_output=True,text=True)
  assert (p.returncode==0)==ok,(args,p.stdout,p.stderr)
 run('cook-grid',12,artifact);before=artifact.read_bytes()
 run('inspect',artifact);run('pages',artifact,pages)
 assert pages.read_bytes()[:8]==b'DWVGPAG1'
 run('cook-grid',12,artifact,ok=False);assert artifact.read_bytes()==before
 run('pages',artifact,pages,ok=False)
 run('cook-grid',100000,root/'huge',ok=False);assert not (root/'huge').exists()
 bad=root/'bad.vgc';bad.write_bytes(b'bad'+b'\0'*197)
 run('inspect',bad,ok=False);run('pages',bad,root/'absent',ok=False)
 assert not (root/'absent').exists() and not list(root.glob('*.staging'))
print('PASS CLI inspect, procedural cook, page validation, malformed input, existing output preservation and scratch cleanup')
