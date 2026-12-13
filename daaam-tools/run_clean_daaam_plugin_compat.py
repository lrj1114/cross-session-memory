"""Run the pristine entrypoint with one explicit native plugin lifetime workaround.
No pipeline algorithms or workload settings are modified by this wrapper.
"""
import contextlib,runpy,sys,json,os
from pathlib import Path
import hydra_python
configs=[]
@contextlib.contextmanager
def keep_plugins_loaded(*paths,allow=True,verbose=True,trace_allocations=True):
 c=hydra_python.ExternalPluginConfig();c.allow=allow;c.verbose=verbose;c.trace_allocations=trace_allocations;c.paths=list(paths)
 hydra_python.init_plugins(c);configs.append(c)
 yield c
 # ActiveWindow and graph objects outlive initialize_pipeline; no dlclose here.
hydra_python.external_plugins=keep_plugins_loaded
ROOT=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104')
print('COMPATIBILITY WORKAROUND: keep native plugin loaded while pipeline objects live',flush=True)
sys.argv=[str(ROOT/'sources/DAAAM/scripts/run_pipeline.py'),*sys.argv[1:]]
runpy.run_path(sys.argv[0],run_name='__main__')
