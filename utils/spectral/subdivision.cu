// Appended to the interval primitives from spectral_interval.cu. No fast math.
__device__ bool right(Vec *e,int x,int y,int z,int) {
    I X,Y,Z,P,Q,R,D; int n=0;
    for (int i=0;i<=int(x==1);++i) for (int j=0;j<=int(y==1);++j) for (int k=0;k<=int(z==1);++k) {
        int p=bit(x,i), q=bit(y,j), r=bit(z,k);
        Vec a=e[2*q+r], b=e[4+2*p+z-r], c=e[8+2*(x-p)+y-q];
        if (x!=1 && y!=1 && z!=1 && !ball(a,b,c,10)) return false;
        X=X+dotV(a,e[2*(y-q)+z-r]); Y=Y+dotV(b,e[4+2*(x-p)+r]); Z=Z+dotV(c,e[8+2*p+q]);
        P=P+dotV(a,b); Q=Q+dotV(a,c); R=R+dotV(b,c);
        D=D+dotV(a,crossV(b,c)); ++n;
    }
    if (__dmul_rd(1000.,D.l)<n) return false;
    X=100*X-n; Y=100*Y-n; Z=100*Z-n;
    P=100*P; Q=100*Q; R=100*R;
    I t=X*Y-P*P;
    return X.l>0 && t.l>0 && (t*Z+2*P*Q*R-X*R*R-Y*Q*Q).l>0;
}
// path stores one octant (xyz bits) per depth, most significant first.
// Reconstruct normalized derivatives by bilinear subdivision of the *edges*.
// Never round a child displacement to binary32.
extern "C" __global__ void visit(const float *cells,const int *roots,const int *paths,
                                unsigned char *flags,int n,int level,int method,int scan) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=n) return;
    int root=scan ? (level ? id/8 : id) : roots[id];
    int path=scan ? id%8 : paths[id];
    const float *f=cells+24*root;
    Vec e[12],centre[3]={};
    for(int j=0;j<3;++j) {
        int s=4>>j;
        for(int t=0;t<4;++t) {
            int a=(t/s)*2*s+t%s,b=a+s;
            e[4*j+t]={I(f[b])-f[a]+(j==0),I(f[b+8])-f[a+8]+(j==1),I(f[b+16])-f[a+16]+(j==2)};
        }
        for(int k=level-1;k>=0;--k){
            int v=path>>(3*k), p=(v>>(j==0?1:2))&1, q=(v>>(j==2?1:0))&1;
            Vec a[4];
            for(int t=0;t<4;++t) a[t]=blend(e+4*j,p+t/2,q+t%2);
            for(int t=0;t<4;++t) e[4*j+t]=a[t];
        }
    }
    // The full scan never short-circuits on a witness. Adaptive visits use the same
    // nine-point screen as the initial pass; abstention (4) is not a violation.
    if(!scan && level){
        for(int t=0;t<8;++t){
            Vec a=e[t%4],b=e[4+(t/4)*2+t%2],c=e[8+t/2];
            if((probe(a,b,c,0)|probe(a,b,c,1))&3){flags[id]=2;return;}
        }
        for(int j=0;j<3;++j)centre[j]=blend(e+4*j,1,1);
        if(probe(centre[0],centre[1],centre[2],0)&1){flags[id]=2;return;}
    }
    flags[id]=1;
    for(int t=0;t<27;++t){
        int p=t/9,q=t/3%3,r=t%3;
        if(!(method==2 ? right(e,p,q,r,0):group(e,p,q,r,method==0)))return;
    }
    flags[id]=0;
}
