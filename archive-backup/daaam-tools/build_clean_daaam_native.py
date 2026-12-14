"""Build pristine native sources in separate prefix; share unchanged dependency packages."""
import subprocess,os,json,time
from pathlib import Path
r=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104');root=Path('/home/jialianzheng');envdir=root/'daaam-runtime/env';prefix=r/'native/install'
env=os.environ.copy();env.update(PATH=f'{root}/.venvs/daaam/bin:{envdir}/bin:'+env['PATH'],CC=str(envdir/'bin/x86_64-conda-linux-gnu-cc'),CXX=str(envdir/'bin/x86_64-conda-linux-gnu-c++'),LD_LIBRARY_PATH=f'{prefix}/lib:{root}/daaam-ws/install/lib:{envdir}/lib',PKG_CONFIG_PATH=f'{envdir}/lib/pkgconfig')
for name,source,opts in [('hydra','Hydra',['-DHYDRA_ENABLE_PYTHON=ON','-DHYDRA_ENABLE_EVAL=OFF','-DHYDRA_ENABLE_ROS_INSTALL_LAYOUT=OFF']),('khronos','Khronos/khronos',[])]:
 start=time.time();build=r/'native/build'/name
 common=[f'-DCMAKE_INSTALL_PREFIX={prefix}',f'-DCMAKE_PREFIX_PATH={prefix};{root}/daaam-ws/install;{envdir}','-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF','-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF','-DCMAKE_INSTALL_LIBDIR=lib',f'-DCMAKE_BUILD_RPATH={prefix}/lib;{root}/daaam-ws/install/lib;{envdir}/lib',f'-DCMAKE_INSTALL_RPATH={prefix}/lib;{root}/daaam-ws/install/lib;{envdir}/lib',f'-DPython_EXECUTABLE={root}/.venvs/daaam/bin/python','-DCMAKE_POLICY_VERSION_MINIMUM=3.5']
 commands=[[str(envdir/'bin/cmake'),'-S',str(r/'sources'/source),'-B',str(build),'-G','Ninja',*common,*opts],[str(envdir/'bin/cmake'),'--build',str(build),'-j','8'],[str(envdir/'bin/cmake'),'--install',str(build)]]
 with (r/'logs'/f'clean-{name}-build.log').open('w') as log:
  for cmd in commands:
   log.write('COMMAND '+repr(cmd)+'\n');log.flush();subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 print(name,'clean source installed',round(time.time()-start,1),'seconds',flush=True)
