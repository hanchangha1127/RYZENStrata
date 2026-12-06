#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

// Text DMTP, 16 Q heads, two KV heads, width 256. Each CTA streams one
// partition of the caller-selected KV positions. The scores never leave VGPRs.
constexpr int D = 256, PART = 512, WARPS = 4;
__device__ __forceinline__ float unpack(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t pack(float x) {
    uint32_t n=__float_as_uint(x);
    return (n + 0x7fff + ((n >> 16) & 1)) >> 16;
}
__global__ void partial_attention(const uint16_t* q,const uint16_t* k,const uint16_t* v,
                                  int klen,int parts,float* sums) {
    int p=blockIdx.x,h=blockIdx.y,t=blockIdx.z,lane=threadIdx.x%32,w=threadIdx.x/32;
    float query[8], accum[8]={};
    const uint16_t* qr=q+((long long)t*16+h)*D;
    for(int j=0;j<8;j++) query[j]=unpack(qr[j*32+lane]);
    float m=-INFINITY,z=0.0f;
    for(int i=p*PART+w;i<min(klen,(p+1)*PART);i+=WARPS) {
        long long base=((long long)i*2+h/8)*D+lane;
        float s=0;
        for(int j=0;j<8;j++) s=fmaf(query[j],unpack(k[base+j*32]),s);
        for(int dist=16;dist;dist/=2) s+=__shfl_down(s,dist,32);
        s=__shfl(s,0,32)*0.0625f;
        float nm=fmaxf(m,s), alpha=expf(m-nm), beta=expf(s-nm);
        z=fmaf(z,alpha,beta);m=nm;
        for(int j=0;j<8;j++) accum[j]=fmaf(accum[j],alpha,beta*unpack(v[base+j*32]));
    }
    __shared__ float numer[WARPS][D],mz[WARPS][2], factor[WARPS];
    for(int j=0;j<8;j++) numer[w][lane+j*32]=accum[j];
    if(lane==0) { mz[w][0]=m; mz[w][1]=z; }
    __syncthreads();
    float* dst=sums+(((long long)t*16+h)*parts+p)*(D+2);
    if(threadIdx.x==0) {
        float maxval=-INFINITY,den=0;
        for(int i=0;i<WARPS;i++) maxval=fmaxf(maxval,mz[i][0]);
        for(int i=0;i<WARPS;i++) {factor[i]=expf(mz[i][0]-maxval);den=fmaf(mz[i][1],factor[i],den);}
        dst[D]=maxval;dst[D+1]=den;
    }
    __syncthreads();
    for(int c=threadIdx.x;c<D;c+=blockDim.x) {
        float val=0; for(int i=0;i<WARPS;i++) val=fmaf(numer[i][c],factor[i],val); dst[c]=val;
    }
}
__global__ void merge_partitions(const float *sums,int parts,uint16_t* out) {
    int h=blockIdx.x,t=blockIdx.y,c=threadIdx.x;
    const float* src=sums+((long long)t*16+h)*parts*(D+2);
    __shared__ float maxval, denom;
    if(c==0) {
        float m=-INFINITY;for(int i=0;i<parts;i++)m=fmaxf(m,src[i*(D+2)+D]);
        float z=0;for(int i=0;i<parts;i++)z=fmaf(expf(src[i*(D+2)+D]-m),src[i*(D+2)+D+1],z);
        maxval=m;denom=z;
    }
    __syncthreads();
    float num=0; for(int i=0;i<parts;i++)num=fmaf(expf(src[i*(D+2)+D]-maxval),src[i*(D+2)+c],num);
    out[((long long)t*16+h)*D+c]=pack(num/denom);
}
extern "C" __declspec(dllexport) int dmtp_attention(const uint16_t* q,const uint16_t* k,const uint16_t* v,int queries,int klen,float* sums,uint16_t* out,hipStream_t stream) {
    if(queries<=0 || klen<=0)return hipErrorInvalidValue;
    int parts=(klen+PART-1)/PART;
    hipLaunchKernelGGL(partial_attention,dim3(parts,16,queries),dim3(WARPS*32),0,stream,q,k,v,klen,parts,sums);
    auto rc=hipGetLastError(); if(rc!=hipSuccess)return rc;
    hipLaunchKernelGGL(merge_partitions,dim3(16,queries),dim3(D),0,stream,sums,parts,out);
    return hipGetLastError();
}
