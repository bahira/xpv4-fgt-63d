#define X_DIM 63
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


/* Lifted 64D FGT Index: K[0..62] = x, K[63] = -0.5 * ||x||^2 */
typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], mean_i8[64];
    float scale, mean_sc, radius;
} FGTSuperPage;

typedef struct {
    int N, M2, P;
    FGTSuperPage *pages;
    int8_t *C_L_q, *C_U_q, *l2_i8, *k_i8;
    float *C_scale, *l2_sc, *C_radius;
} FGT63D;

static void build_fgt_cloud(int N, int mode_pos, float *out_mode_center, float **out_X_lifted, FGT63D *fgt){
    /* N points in 63D: smooth background clusters + dense Gaussian mode around mode_center */
    float *X = aligned_alloc64((size_t)N*64*4);
    int M2 = N/16, P = N/256;
    #pragma omp parallel
    {
        uint64_t rng = 4242ULL + (uint64_t)omp_get_thread_num()*0x9e3779b97f4a7c15ULL;
        float base[X_DIM];
        #pragma omp for schedule(static)
        for(int g=0;g<M2;g++){
            for(int d=0;d<X_DIM;d++) base[d]=0.35f*rand_normal(&rng);
            for(int i=0;i<16;i++){
                int t=g*16+i; float n2=0;
                for(int d=0;d<X_DIM;d++){ float v=base[d]+0.03f*rand_normal(&rng); X[t*64+d]=v; n2+=v*v; }
                X[t*64+63] = -0.5f * n2;
            }
        }
    }
    /* Plant a tight 32-particle cluster (dense mode) around out_mode_center in 63D */
    uint64_t r0 = 77777ULL;
    for(int d=0;d<X_DIM;d++) out_mode_center[d] = 0.55f * rand_normal(&r0);
    for(int j=0;j<32;j++){
        int t = mode_pos + j;
        float n2=0;
        for(int d=0;d<X_DIM;d++){ float v=out_mode_center[d]+0.05f*rand_normal(&r0); X[t*64+d]=v; n2+=v*v; }
        X[t*64+63] = -0.5f * n2;
    }

    fgt->N=N; fgt->M2=M2; fgt->P=P;
    fgt->pages = aligned_alloc64((size_t)P*sizeof(FGTSuperPage));
    fgt->C_L_q=aligned_alloc64((size_t)M2*64); fgt->C_U_q=aligned_alloc64((size_t)M2*64); fgt->C_scale=aligned_alloc64((size_t)M2*4);
    fgt->l2_i8=aligned_alloc64((size_t)M2*64); fgt->l2_sc=aligned_alloc64((size_t)M2*4); fgt->C_radius=aligned_alloc64((size_t)M2*4);
    fgt->k_i8=aligned_alloc64((size_t)N*64);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<P;p++){
        float pm[64],pM[64],pmn[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0};
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=X[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;sk[d]+=kv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca; fgt->C_scale[g]=csc;
            for(int d=0;d<64;d++){fgt->C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));fgt->C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++)fgt->k_i8[t*64+d]=clamp_i8((int)lrintf(X[t*64+d]*ic));}
            float ka=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;pmn[d]+=sk[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);}
            float k2=ka/127.0f,ik2=127.0f/ka,qm[64]; fgt->l2_sc[g]=k2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));fgt->l2_i8[g*64+d]=qv;qm[d]=qv*k2;}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=X[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} fgt->C_radius[g]=sqrtf(mr);
        }
        FGTSuperPage *sp=&fgt->pages[p];
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f;for(int d=0;d<64;d++){pmn[d]*=0.0625f;if(fabsf(pmn[d])>pka)pka=fabsf(pmn[d]);}
        float pksc=pka/127.0f,ipk=127.0f/pka,pqm[64]; sp->mean_sc=pksc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pmn[d]*ipk));sp->mean_i8[d]=qv;pqm[d]=qv*pksc;}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=X[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
    *out_X_lifted = X;
}

/* Exact Euclidean Fast Gauss Transform & Mean-Shift Step in 63D.
   L0 survivors are evaluated in exact FP32 (the int8 dot mispredicts the
   lifted -0.5*||x||^2 term at small sigma). */
static void fgt_63d_step(const FGT63D *fgt, const float *X_fp32, const float *q_63, float sigma,
                         double *out_log_kde, float *out_meanshift_63, int *out_ck)
{
    float beta = 1.0f / (sigma * sigma);
    float Q[64], qn2 = 0.0f;
    /* Lift Q = [beta * 8 * q_63, beta * 8] so <Q, K>/8 = beta*<q,x> - 0.5*beta*||x||^2 */
    for(int d=0;d<X_DIM;d++){ Q[d] = beta * 8.0f * q_63[d]; qn2 += q_63[d]*q_63[d]; }
    Q[63] = beta * 8.0f;

    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult = pq.qs * 0.125f, q_err_slack = pq.q_l1_err * 127.0f * 0.125f, q_ball_mult = pq.q_l2 * 0.125f;
    const float ln16 = 2.772588722f, ln256 = 5.545177444f, delta_cut = 5.5f;

    int P = fgt->P, mt = omp_get_max_threads();
    float *page_ub = alloca((size_t)P*4), *page_l3 = alloca((size_t)P*4);
    int *tti = alloca((size_t)mt*8*4); float *ttv = alloca((size_t)mt*8*4);
    float *tm = alloca((size_t)mt*4); double *tl = alloca((size_t)mt*8);
    float *tacc = aligned_alloc64((size_t)mt*256);
    float m_best = -1e30f, thresh=0, thresh_l2=0, thresh_zero=0;
    int ck = 0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid = omp_get_thread_num(), nthr = omp_get_num_threads();
        int *li = &tti[tid*8]; float *lv = &ttv[tid*8];
        for(int k=0;k<8;k++){li[k]=0; lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const FGTSuperPage *sp = &fgt->pages[p]; float psc = sp->scale;
            float ub_box = (float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc + q_err_slack*psc;
            float l3_s = (float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->mean_i8)*base_mult*sp->mean_sc;
            page_l3[p] = l3_s;
            float ub_ball = l3_s + q_err_slack*sp->mean_sc + q_ball_mult*sp->radius;
            float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
            page_ub[p] = ub;
            if(ub > lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            for(int i=0;i<8;i++){
                int p=t8[i]; if(p>=P)continue;
                for(int pc=0;pc<16;pc++){
                    int g=p*16+pc; float csc=fgt->C_scale[g];
                    float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&fgt->C_L_q[g*64],&fgt->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                    float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&fgt->l2_i8[g*64])*base_mult*fgt->l2_sc[g];
                    float ub_ball=l2_s+q_err_slack*fgt->l2_sc[g]+q_ball_mult*fgt->C_radius[g];
                    if((ub_box<ub_ball?ub_box:ub_ball) < m_best-delta_cut) continue;
                    /* exact FP32 probe so m_best is exact */
                    for(int j=0;j<16;j++){int t=g*16+j;float s=dot64_fp32(Q,&X_fp32[t*64])*0.125f;if(s>m_best)m_best=s;}
                }
            }
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
        }
        float m=-1e30f; double l=0; float acc[64]={0};
        #pragma omp for schedule(dynamic, 32) nowait
        for(int p=0;p<P;p++){
            float pub = page_ub[p];
            if(pub < thresh_zero) continue;
            if(pub < thresh_l2){
                const FGTSuperPage *sp = &fgt->pages[p]; float s = page_l3[p] + ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,sp->mean_i8,sp->mean_sc);l=l*(double)al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,sp->mean_i8,w*sp->mean_sc);l+=w;}
                continue;
            }
            if(pub < thresh){
                for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&fgt->l2_i8[g*64])*base_mult*fgt->l2_sc[g]+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&fgt->l2_i8[g*64],fgt->l2_sc[g]);l=l*(double)al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&fgt->l2_i8[g*64],w*fgt->l2_sc[g]);l+=w;}}
                continue;
            }
            for(int pc=0;pc<16;pc++){
                int g=p*16+pc; float csc=fgt->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&fgt->C_L_q[g*64],&fgt->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&fgt->l2_i8[g*64])*base_mult*fgt->l2_sc[g];
                float ub_ball=l2_s+q_err_slack*fgt->l2_sc[g]+q_ball_mult*fgt->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball) < thresh){
                    float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&fgt->l2_i8[g*64],fgt->l2_sc[g]);l=l*(double)al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&fgt->l2_i8[g*64],w*fgt->l2_sc[g]);l+=w;}
                } else {
                    ck++; int bt=g*16;
                    for(int i=0;i<16;i++){
                        int t = bt + i;
                        const float *xt = &X_fp32[t*64];
                        float s = dot64_fp32(Q, xt) * 0.125f;
                        if(s>m){float al=(l==0)?0:expf(m-s);for(int d=0;d<X_DIM;d++)acc[d]=acc[d]*al+xt[d];l=l*al+1;m=s;}
                        else{float w=expf(s-m);for(int d=0;d<X_DIM;d++)acc[d]+=w*xt[d];l+=w;}
                    }
                }
            }
        }
        tm[tid]=m; tl[tid]=l; memcpy(&tacc[tid*64], acc, 256);
    }
    int nt=omp_get_max_threads(); float gm=-1e30f; for(int i=0;i<nt;i++) if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    double gl=0; float gacc[64]={0};
    for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*tacc[i*64+d];}
    float il=(float)(1.0/gl);
    for(int d=0;d<X_DIM;d++) out_meanshift_63[d] = gacc[d]*il;
    /* Exact log sum exp(-0.5*beta*||q - x_t||^2) = gm + ln(gl) - 0.5*beta*||q||^2 */
    *out_log_kde = (double)gm + log(gl) - 0.5 * (double)beta * (double)qn2;
    *out_ck = ck;
    free(tacc);
}

static void fgt_gt(const float *X, int N, const float *q_63, float sigma, double *out_log_kde, float *out_ms_63){
    float beta = 1.0f / (sigma * sigma);
    int mt=omp_get_max_threads(); float *tm=alloca(mt*4); double *tl=alloca(mt*8); float *ta=aligned_alloc64((size_t)mt*256);
    #pragma omp parallel
    {
        int tid=omp_get_thread_num(); float m=-1e30f; double l=0; float acc[64]={0};
        #pragma omp for schedule(static)
        for(int t=0;t<N;t++){
            float dist2=0; const float *xt=&X[t*64];
            for(int d=0;d<X_DIM;d++){ float df=q_63[d]-xt[d]; dist2+=df*df; }
            float s = -0.5f * beta * dist2;
            if(s>m){float al=(l==0)?0:expf(m-s);for(int d=0;d<X_DIM;d++)acc[d]=acc[d]*al+xt[d];l=l*al+1;m=s;}
            else{float w=expf(s-m);for(int d=0;d<X_DIM;d++)acc[d]+=w*xt[d];l+=w;}
        }
        tm[tid]=m; tl[tid]=l; memcpy(&ta[tid*64],acc,256);
    }
    float gm=-1e30f; for(int i=0;i<mt;i++) if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    double gl=0; float gacc[64]={0};
    for(int i=0;i<mt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int d=0;d<X_DIM;d++)gacc[d]+=w*ta[i*64+d];}
    float il=(float)(1.0/gl); for(int d=0;d<X_DIM;d++) out_ms_63[d]=gacc[d]*il;
    *out_log_kde = (double)gm + log(gl); free(ta);
}

static float l2_dist(const float *a, const float *b, int D){
    double s=0; for(int d=0;d<D;d++){double df=a[d]-b[d]; s+=df*df;} return (float)sqrt(s);
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    int mode_pos = smoke ? 5120 : 742176;

    float mode_center[X_DIM], *X; FGT63D fgt;
    build_fgt_cloud(N, mode_pos, mode_center, &X, &fgt);

    /* noisy probe displaced from the 63D density mode, then 4 Mean-Shift steps */
    float q_xp[X_DIM], q_gt[X_DIM]; uint64_t r=123;
    for(int d=0;d<X_DIM;d++){
        float v = mode_center[d] + 0.14f*rand_normal(&r);
        q_xp[d]=v; q_gt[d]=v;
    }

    printf("=== 63D EXACT FAST GAUSS TRANSFORM & EUCLIDEAN MEAN-SHIFT (N=%d) ===\n", N);
    printf("Initial Probe L2 Distance to True 63D Density Mode = %.4f\n", l2_dist(q_xp, mode_center, X_DIM));

    float sigmas[4] = {0.50f, 0.35f, 0.25f, 0.18f};
    double tot_xp=0, tot_gt=0;
    for(int step=0; step<4; step++){
        double lkde_xp, lkde_gt; float next_xp[X_DIM], next_gt[X_DIM]; int ck=0;
        double t0=now_ms(); fgt_63d_step(&fgt, X, q_xp, sigmas[step], &lkde_xp, next_xp, &ck); double dx=now_ms()-t0; tot_xp+=dx;
        double tg=now_ms(); fgt_gt(X, N, q_gt, sigmas[step], &lkde_gt, next_gt); double dg=now_ms()-tg; tot_gt+=dg;
        memcpy(q_xp, next_xp, X_DIM*4); memcpy(q_gt, next_gt, X_DIM*4);
        printf("  MeanShift Step %d (sigma=%.2f): XPv4=%.3fms vs ExactGT=%.2fms (%.1fx) | ck=%5d/%d | logKDE: XP=%.4f GT=%.4f | DistToMode=%.4f\n",
               step+1, sigmas[step], dx, dg, dg/dx, ck, fgt.M2, lkde_xp, lkde_gt, l2_dist(q_xp, mode_center, X_DIM));
    }
    printf("TOTAL 4-STEP 63D FAST GAUSS MODE-SEEKING: XPv4=%.3fms vs Exact BruteForce=%.2fms (%.1fx)\n",
           tot_xp, tot_gt, tot_gt/tot_xp);

    free(X); free(fgt.pages); free(fgt.C_L_q); free(fgt.C_U_q);
    free(fgt.l2_i8); free(fgt.k_i8); free(fgt.C_scale); free(fgt.l2_sc); free(fgt.C_radius);
    return 0;
}
