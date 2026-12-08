"""Worker-side CUDA visibility probe before exec of LAMMPS; no model evaluation."""
import argparse,ctypes,json,os,socket,sys
from pathlib import Path

TOKEN='__SO3LR_VISIBLE_GPU_COUNT__'

def configured_command(command,visible):
    if visible<1 or command.count(TOKEN)!=1:
        raise RuntimeError('Expected CUDA devices and exactly one Kokkos GPU-count token')
    return [str(visible) if value==TOKEN else value for value in command]

def probe(runtime,driver,local):
    count=ctypes.c_int()
    status=runtime.cudaGetDeviceCount(ctypes.byref(count))
    if status or count.value<1:raise RuntimeError(f'cudaGetDeviceCount status={status} count={count.value}')
    selected=local%count.value
    bus=ctypes.create_string_buffer(32)
    status=runtime.cudaDeviceGetPCIBusId(bus,32,selected)
    if status:raise RuntimeError(f'cudaDeviceGetPCIBusId status={status}')
    status=driver.cuInit(0)
    if status:raise RuntimeError(f'cuInit status={status}')
    device=ctypes.c_int()
    status=driver.cuDeviceGetByPCIBusId(ctypes.byref(device),bus)
    if status:raise RuntimeError(f'cuDeviceGetByPCIBusId status={status}')
    uuid=(ctypes.c_ubyte*16)()
    status=driver.cuDeviceGetUuid(ctypes.byref(uuid),device)
    if status:raise RuntimeError(f'cuDeviceGetUuid status={status}')
    return count.value,selected,bytes(uuid).hex(),bus.value.decode('ascii')

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();command=a.command
    if command and command[0]=='--':command=command[1:]
    runtime=ctypes.CDLL('libcudart.so')
    driver=ctypes.CDLL('libcuda.so.1')
    local=int(os.environ.get('SLURM_LOCALID',os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0')))
    rank=int(os.environ['SLURM_PROCID'])
    count,selected,uuid,bus=probe(runtime,driver,local)
    command=configured_command(command,count)
    record=dict(rank=rank,hostname=socket.gethostname(),local_rank=local,visible_count=count,selected_ordinal=selected,
        expected_uuid=uuid,pci_bus_id=bus,command=command,
        environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','SLURM_STEP_GPUS','SLURM_JOB_GPUS','SLURM_LOCALID','OMPI_COMM_WORLD_LOCAL_RANK')})
    (a.case/f'binding-{rank}.json').write_text(json.dumps(record,indent=2)+'\n')
    os.execv(command[0],command)

if __name__=='__main__':main()
