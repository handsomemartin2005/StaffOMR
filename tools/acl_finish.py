"""Finish dependent trials only after their exact local parent processes have terminated."""
import argparse,subprocess,sys,time,os,ctypes
from pathlib import Path
from acl_cohorts import D,ROOT,load,save

def await_parents(pids):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.WaitForSingleObject.restype=ctypes.c_uint32
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handles=[]
    for pid in pids:
        handle=kernel.OpenProcess(0x100000,False,pid)
        if handle:handles.append((pid,handle))
        elif ctypes.get_last_error()!=87:raise ctypes.WinError(ctypes.get_last_error())
    for pid,handle in handles:
        print('WAITING_FOR',pid,flush=True)
        if kernel.WaitForSingleObject(handle,0xffffffff)!=0:raise ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(handle);print('PARENT_EXIT',pid,flush=True)

def command(script,*args):
    print('RUN',script,args,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'tools'/script),*args],cwd=ROOT,check=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parents',nargs='*',type=int,default=[]);a=ap.parse_args()
    if a.parents:await_parents(a.parents)
    jobs=load(D/'runs/protocol.json')['jobs']
    assert len(jobs)==243
    missing=[j for j in jobs if not (D/'runs'/j[2]/f'{j[0]}_{j[1]}'/j[3]/j[4]/'result.json').is_file()]
    if missing:raise RuntimeError(f'{len(missing)} parent experiments incomplete: {missing[:3]}')
    for tool in ('acl_dense_extension.py','acl_gs_diagnostic.py','acl_replication.py','acl_replication_dense.py'):command(tool)
    command('acl_rescore.py','--strict','--audit');command('acl_report.py','--strict')
    print('VERIFIED_QUEUE_COMPLETE',flush=True)
if __name__=='__main__':main()
