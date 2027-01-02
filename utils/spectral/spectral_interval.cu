// A4 validation: outward-rounded binary64 enclosures, not the optimisation kernel.
// A cell holds the 3 x 8 original float32 displacements, last tensor axis varies fastest.
struct I {
    double l, h;
    __device__ I(double x=0):l(x),h(x) {}
    __device__ I(double a,double b):l(a),h(b) {}
};
__device__ I operator+(I a,I b) { return I(__dadd_rd(a.l,b.l),__dadd_ru(a.h,b.h)); }
__device__ I operator-(I a,I b) { return I(__dsub_rd(a.l,b.h),__dsub_ru(a.h,b.l)); }
__device__ I operator*(I a,I b) {
    double l=fmin(fmin(__dmul_rd(a.l,b.l),__dmul_rd(a.l,b.h)),fmin(__dmul_rd(a.h,b.l),__dmul_rd(a.h,b.h)));
    double h=fmax(fmax(__dmul_ru(a.l,b.l),__dmul_ru(a.l,b.h)),fmax(__dmul_ru(a.h,b.l),__dmul_ru(a.h,b.h)));
    return I(l,h);
}
struct Vec { I x,y,z; };
__device__ Vec operator+(Vec a,Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ Vec mid(Vec a,Vec b) {
    Vec c=a+b;
    return {c.x*0.5,c.y*0.5,c.z*0.5};
}
__device__ Vec crossV(Vec a,Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
__device__ I dotV(Vec a,Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ bool ball(Vec a,Vec b,Vec c,I radius) {
    I rr=radius*radius, aa=dotV(a,a), bb=dotV(b,b), cc=dotV(c,c);
    if ((aa+bb+cc).h<rr.l) return true;
    I x=rr-aa, y=rr-bb, z=rr-cc, xy=dotV(a,b), xz=dotV(a,c), yz=dotV(b,c);
    I t=x*y-xy*xy;
    return x.l>0 && t.l>0 && (t*z-2*xy*xz*yz-x*yz*yz-y*xz*xz).l>0;
}
// Linear interpolation at the 0, 1/2 or 1 coordinates of a child corner.
__device__ Vec pick(Vec a,Vec b,int i) { return i==0 ? a : i==2 ? b : mid(a,b); }
__device__ Vec blend(Vec *e,int i,int j) {
    return pick(pick(e[0],e[1],j),pick(e[2],e[3],j),i);
}
__device__ int bit(int sum,int index) { return sum==1 ? index : sum/2; }
__device__ bool inverse(Vec a,Vec b,Vec c,I d,int count) {
    return __dmul_rd(1000.0,d.l)>=count && ball(a,b,c,10*d);
}
// Enumerate one Bernstein group (one, two, four or eight edge triples).
__device__ bool group(Vec *e,int x,int y,int z,int separate) {
    Vec a={},b={},c={}; I d; int count=0;
    for (int i=0;i<=int(x==1);++i) for (int j=0;j<=int(y==1);++j) for (int k=0;k<=int(z==1);++k) {
        int p=bit(x,i), q=bit(y,j), r=bit(z,k);
        Vec u=e[2*q+r], v=e[4+2*p+z-r], w=e[8+2*(x-p)+y-q];
        if (separate!=2 && x!=1 && y!=1 && z!=1 && !ball(u,v,w,10)) return false;
        Vec h=crossV(v,w), l=crossV(w,u), m=crossV(u,v);
        I det=dotV(u,h);
        if (separate==2) { // Parent determinant floor alone. No K restriction on normal.
            d=d+det; ++count;
        } else if (separate) {
            if (!inverse(h,l,m,det,1)) return false;
        } else {
            a=a+h; b=b+l; c=c+m; d=d+det; ++count;
        }
    }
    if (separate==2) return __dmul_rd(1000.0,d.l)>=count;
    return separate || inverse(a,b,c,d,count);
}
extern "C" __global__ void audit(const float *cells,unsigned char *fail,int n,int separate,int children) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if (id>=n) return;
    const float *f=cells+24*(children ? id/8 : id);
    Vec e[12];
    for (int j=0;j<3;++j) {
        int s=4>>j;
        for (int t=0;t<4;++t) {
            int a=(t/s)*2*s+t%s, b=a+s;
            e[4*j+t]={I(f[b])-f[a]+(j==0), I(f[b+8])-f[a+8]+(j==1), I(f[b+16])-f[a+16]+(j==2)};
        }
        if (children) {
            int x=(id>>2)&1, y=(id>>1)&1, z=id&1;
            int p=j==0 ? y : x, q=j==2 ? y : z;
            Vec a[4];
            for (int t=0;t<4;++t) a[t]=blend(e+4*j,p+t/2,q+t%2);
            for (int t=0;t<4;++t) e[4*j+t]=a[t];
        }
    }
    fail[id]=1;
    for (int t=0;t<27;++t) if (!group(e,t/9,t/3%3,t%3,separate)) return;
    fail[id]=0;
}

// Diagnostic only. Unlike a failed sufficient control, a negative minor at
// a real point proves a violation. Bits: 1 compression, 2 stretch, 4 abstain.
__device__ int probe(Vec a,Vec b,Vec c,int forward) {
    I k=forward ? -1 : 100, d=forward ? -100 : 1;
    I x=k*dotV(a,a)-d, y=k*dotV(b,b)-d, z=k*dotV(c,c)-d;
    I p=k*dotV(a,b), q=k*dotV(a,c), r=k*dotV(b,c);
    I t=x*y-p*p, w=t*z+2*p*q*r-x*r*r-y*q*q;
    if (x.h<0 || t.h<0 || w.h<0) return forward ? 2 : 1;
    return (x.l>0 && t.l>0 && w.l>0) ? 0 : 4;
}
extern "C" __global__ void nine(const float *cells,unsigned char *flags,int n) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if (id>=n) return;
    const float *f=cells+24*id;
    int status=0;
    Vec centre[3]={};
    for (int v=0;v<8;++v) {
        Vec j[3];
        for (int i=0;i<3;++i) {
            int a=v&~(4>>i), b=v|(4>>i);
            j[i]={I(f[b])-f[a]+(i==0),I(f[b+8])-f[a+8]+(i==1),I(f[b+16])-f[a+16]+(i==2)};
            if (v==a) centre[i]=centre[i]+j[i];
        }
        status|=probe(j[0],j[1],j[2],0)|probe(j[0],j[1],j[2],1);
    }
    for (int i=0;i<3;++i) {
        Vec a=centre[i];
        centre[i]={a.x*0.25,a.y*0.25,a.z*0.25};
    }
    // A strict corner stretch bound extends to the centre by convexity.
    flags[id]=status|probe(centre[0],centre[1],centre[2],0);
}

// An interval strictly below zero at a half-grid point proves a negative determinant.
extern "C" __global__ void negative(const float *cells, unsigned char *flags, int n) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=n) return;
    const float *f=cells+24*id;
    Vec e[12];
    for(int j=0;j<3;++j) for(int t=0;t<4;++t) {
        int s=4>>j, a=(t/s)*2*s+t%s,b=a+s;
        e[4*j+t]={I(f[b])-f[a]+(j==0),I(f[b+8])-f[a+8]+(j==1),I(f[b+16])-f[a+16]+(j==2)};
    }
    flags[id]=0;
    for(int k=0;k<27;++k) {
        int i=k/9,j=k/3%3,h=k%3;
        I det=dotV(blend(e,j,h),crossV(blend(e+4,i,h),blend(e+8,i,j)));
        if(det.h<0) {flags[id]=k+1;return;}
    }
}
