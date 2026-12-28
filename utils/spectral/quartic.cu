// Nodes are derivatives in original coordinates, including when subdividing.
// Bernstein interpolation at 0,1/4,...,1 along each axis (positive factor 36^3).

__device__ Vec deriv(const float* f, int axis, int x, int y) {
    int s=4>>axis;
    Vec r={};
    for (int t=0;t<4;t++) {
        int a=(t/s)*2*s+t%s, b=a+s;
        I w=((t&2)?x:8-x)*((t&1)?y:8-y)/64.;
        r.x=r.x+w*(I(f[b])-f[a]); r.y=r.y+w*(I(f[b+8])-f[a+8]); r.z=r.z+w*(I(f[b+16])-f[a+16]);
    }
    return {r.x+(axis==0), r.y+(axis==1), r.z+(axis==2)};
}
extern "C" __global__ void quartic(const float* u,unsigned char *fail,int child) {
    int k=threadIdx.x, id=blockIdx.x;
    const float* f=u+24*(child?id/8:id);
    // Raw doubles avoid dynamic initialization of shared memory.
    __shared__ double v[2][125];
    if (k<125) {
        int m=child?1:2, i=(k/25)*m, j=(k/5%5)*m, l=(k%5)*m;
        if(child){i+=id&4;j+=(id&2)*2;l+=(id&1)*4;}
        Vec a=deriv(f,0,j,l), b=deriv(f,1,i,l), c=deriv(f,2,i,j);
        I x=100*dotV(a,a)-1, y=100*dotV(b,b)-1, z=100*dotV(c,c)-1;
        I p=100*dotV(a,b), q=100*dotV(a,c), r=100*dotV(b,c);
        I d=(x*y-p*p)*z+2*p*q*r-x*r*r-y*q*q;
        v[0][k]=d.l; v[1][k]=d.h;
    }
    __syncthreads();
    I a;
    for (int s=1;s<=25;s*=5) {
        if(k<125){
            int r=k/s%5, i=k-r*s;
            if(r==0 || r==4) a=36*I(v[0][k],v[1][k]);
            else {
                int p=(r==3?i+4*s:i), q=(r==3?-s:s);
                I b[5]; for(int t=0;t<5;t++)b[t]=I(v[0][p+t*q],v[1][p+t*q]);
                a=(r==2)?26*(b[0]+b[4])-128*(b[1]+b[3])+240*b[2]:
                    144*b[1]-39*b[0]-108*b[2]+48*b[3]-9*b[4];
            }
        }
        __syncthreads();
        if(k<125){v[0][k]=a.l;v[1][k]=a.h;}
        __syncthreads();
    }
    // The host checks a positive definite anchor, the forward norm and det floor.
    int ok=__syncthreads_and(k>=125 || a.l>0);
    if(k==0)fail[id]=!ok;
}
