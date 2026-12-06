"""Single-token and eight-query BF16 GQA on Radeon gfx1151, using the caller's torch HIP stream."""
import ctypes
from pathlib import Path
import torch

dll = ctypes.CDLL(str(Path(__file__).with_name("dmtp_flash.dll")))
ptr = ctypes.c_void_p
dll.dmtp_attention.argtypes = [ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr]
dll.dmtp_attention.restype = ctypes.c_int

def attention(q,k,v):
    if not (q.is_cuda and q.device==k.device==v.device and q.dtype==k.dtype==v.dtype==torch.bfloat16
            and q.ndim==k.ndim==3 and q.shape[1:]==(16,256) and v.shape==k.shape and k.shape[1:]==(2,256)
            and q.shape[0]>0 and k.shape[0]>0):
        raise ValueError("Expected HIP BF16 q[T,16,256] and k/v[K,2,256]")
    q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
    out=torch.empty_like(q)
    workspace=torch.empty((q.shape[0],16,(k.shape[0]+511)//512,258),device=q.device,dtype=torch.float32)
    stream=torch.cuda.current_stream(q.device)
    rc=dll.dmtp_attention(q.data_ptr(),k.data_ptr(),v.data_ptr(),q.shape[0],k.shape[0],workspace.data_ptr(),out.data_ptr(),stream.cuda_stream)
    if rc:raise RuntimeError(f"DMTP fused HIP attention launch failed: hipError {rc}")
    return out
