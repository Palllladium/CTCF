// A4: the determinant and inverse bounds use 4^3 independent edges.
// J is stored by columns. Strict inward tests as in absolute.check (no fast math).
__device__ double dot3(double3 a, double3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ double3 cross3(double3 a, double3 b) {
    return make_double3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ double maxabs(double3 v) { return fmax(fabs(v.x),fmax(fabs(v.y),fabs(v.z))); }
__device__ double3 div3(double3 v, double s) { return make_double3(v.x/s,v.y/s,v.z/s); }
__device__ bool inside(double3 a, double3 b, double3 c, double r) {
    if (!(r>0)) return false;
    if (dot3(a,a)+dot3(b,b)+dot3(c,c)<r*r) return true;
    double s=fmax(1e-12,fmax(r,fmax(maxabs(a),fmax(maxabs(b),maxabs(c)))));
    a=div3(a,s); b=div3(b,s); c=div3(c,s); r/=s;
    double u=r*r-dot3(a,a), v=r*r-dot3(b,b), w=r*r-dot3(c,c);
    double p=-dot3(a,b), q=-dot3(a,c), z=-dot3(b,c), t=u*v-p*p;
    return u>1e-10 && t>1e-10 && t*w+2*p*q*z-u*z*z-v*q*q>1e-10;
}
__device__ double3 edge(const double *x, int i, int d) {
    return make_double3((x[i+d]-x[i])+(d==4), (x[i+d+8]-x[i+8])+(d==2),
                        (x[i+d+16]-x[i+16])+(d==1));
}
extern "C" __global__ void independent(const double *nodes, unsigned char *fail, int n) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if (id>=n) return;
    const double *x=nodes+24*id;
    double h=0;
    for (int i=0;i<24;i++) h=fmax(h,fabs(x[i]-x[i/8*8]));
    const double m=2+2*h, ej=0x1p-38*m, ec=ej*m, ed=ej*(m*m);
    fail[id]=1;
    for (int i=0;i<4;i++) {
        double3 a=edge(x,i,4);
        for (int j=0;j<4;j++) {
            double3 b=edge(x,4*(j/2)+j%2,2), ab=cross3(a,b);
            for (int k=0;k<4;k++) {
                double3 c=edge(x,2*k,1), bc=cross3(b,c);
                double d=dot3(a,bc);
                if (!(d-2*ed>=0.001 && inside(bc,cross3(c,a),ab,10*d-(6*ec+20*ed)))) return;
                if (i%2==j%2 && i/2==k%2 && j/2==k/2 && !inside(a,b,c,10-6*ej)) return;
            }
        }
    }
    fail[id]=0;
}
