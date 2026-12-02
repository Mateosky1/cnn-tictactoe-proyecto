// Exact solver for N x N boards with N <= 6, K in a row (5x5 and 6x6 are used in the project).
// Negamax alpha-beta + TT with D4 canonicalisation + heuristic move ordering + dead-board detection.
// Score from side to move: win -> +(100 - stones at end), loss -> -(...), draw -> 0
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int N=5,K=4,C=25; static uint64_t FULL;
static uint64_t masks[256]; static int nmasks;
static uint64_t cellmasks[36][32]; static int ncm[36];
static int symp[8][36]; static uint64_t symtab[8][8][64]; // [sym][row][rowbits]
#define TTBITS 24
typedef struct { uint64_t key; uint64_t key2; int8_t val; int8_t flag; } TTE;
static TTE *tt=0; static long long nodes;
static inline int popc(uint64_t x){return __builtin_popcountll(x);}
static inline int wins_with(uint64_t b,int m){ for(int i=0;i<ncm[m];i++) if((b&cellmasks[m][i])==cellmasks[m][i]) return 1; return 0;}
void init(int n,int k){ N=n;K=k;C=n*n;FULL=(1ULL<<C)-1; nmasks=0; memset(ncm,0,sizeof ncm);
 int dr[4]={0,1,1,1},dc[4]={1,0,1,-1};
 for(int r=0;r<n;r++)for(int c=0;c<n;c++)for(int d=0;d<4;d++){int rr=r+dr[d]*(k-1),cc=c+dc[d]*(k-1);
  if(rr<0||rr>=n||cc<0||cc>=n)continue; uint64_t m=0; for(int j=0;j<k;j++)m|=1ULL<<((r+dr[d]*j)*n+c+dc[d]*j);
  masks[nmasks++]=m; for(int j=0;j<k;j++){int cell=(r+dr[d]*j)*n+c+dc[d]*j; cellmasks[cell][ncm[cell]++]=m;}}
 for(int s=0;s<8;s++)for(int r=0;r<n;r++)for(int c=0;c<n;c++){int rr=r,cc=c,t;
   for(int q=0;q<(s>>1);q++){t=rr;rr=cc;cc=n-1-t;} if(s&1)cc=n-1-cc; symp[s][r*n+c]=rr*n+cc;}
 for(int s=0;s<8;s++)for(int r=0;r<n;r++)for(int v=0;v<(1<<n);v++){uint64_t o=0;
   for(int c=0;c<n;c++) if((v>>c)&1) o|=1ULL<<symp[s][r*n+c]; symtab[s][r][v]=o;}
 if(!tt) tt=calloc(1ULL<<TTBITS,sizeof(TTE)); else memset(tt,0,(1ULL<<TTBITS)*sizeof(TTE));
}
static inline uint64_t tr(int s,uint64_t b){uint64_t o=0; for(int r=0;r<N;r++) o|=symtab[s][r][(b>>(r*N))&((1u<<N)-1)]; return o;}
static uint64_t canon_op;  // second half of the canonical key (boards up to 36 cells do not fit in one word)
static inline uint64_t canon(uint64_t me,uint64_t op){ uint64_t b1=~0ULL,b2=~0ULL;
 for(int s=0;s<8;s++){uint64_t a=tr(s,me),b=tr(s,op); if(a<b1||(a==b1&&b<b2)){b1=a;b2=b;}} canon_op=b2; return b1;}
static inline uint64_t hsh(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;x*=0xc4ceb9fe1a85ec53ULL;x^=x>>33;return x;}
static int negamax(uint64_t me,uint64_t op,int alpha,int beta){
 nodes++;
 uint64_t occ=me|op, emp=FULL&~occ; int n=popc(occ);
 if(!emp) return 0;
 for(int m=0;m<C;m++) if(((emp>>m)&1) && wins_with(me|(1ULL<<m),m)) return 100-(n+1);
 int thr=-1,nthr=0;
 for(int m=0;m<C;m++) if(((emp>>m)&1) && wins_with(op|(1ULL<<m),m)){ if(!nthr)thr=m; nthr++;}
 if(nthr>=2) return (popc(emp)>=2)? -(100-(n+2)) : 0;
 if(nthr==1){ if(popc(emp)==1) return 0; return -negamax(op,me|(1ULL<<thr),-beta,-alpha);}
 // dead board?  any line free of op (for me) or free of me (for op)?
 int alive=0; for(int i=0;i<nmasks;i++){uint64_t mk=masks[i]; if(!(mk&op)||!(mk&me)){alive=1;break;}}
 if(!alive) return 0;
 int maxv=100-(n+3); if(beta>maxv){beta=maxv; if(alpha>=beta) return beta;}
 int minv=-(100-(n+4)); if(alpha<minv){alpha=minv; if(alpha>=beta) return alpha;}
 uint64_t key=canon(me,op)+1, kb=canon_op; TTE *e=&tt[hsh(key*0x9E3779B97F4A7C15ULL^kb)&((1ULL<<TTBITS)-1)];
 if(e->key==key&&e->key2==kb){ int v=e->val; if(e->flag==0) return v; if(e->flag==1&&v>=beta) return v; if(e->flag==2&&v<=alpha) return v;}
 // heuristic ordering
 int mv[36],sc[36],k2=0;
 for(int m=0;m<C;m++) if((emp>>m)&1){ int s=0;
   for(int i=0;i<ncm[m];i++){uint64_t mk=cellmasks[m][i];
     if(!(mk&op)){int c=popc(mk&me); s+= 1<<(3*c);} if(!(mk&me)){int c=popc(mk&op); s+= (1<<(3*c))*3/4;}}
   mv[k2]=m; sc[k2]=s; k2++;}
 for(int i=1;i<k2;i++){int m=mv[i],s=sc[i],j=i-1; while(j>=0&&sc[j]<s){mv[j+1]=mv[j];sc[j+1]=sc[j];j--;} mv[j+1]=m;sc[j+1]=s;}
 int a0=alpha, bv=-1000;
 for(int i=0;i<k2;i++){int m=mv[i]; int v=-negamax(op,me|(1ULL<<m),-beta,-alpha);
   if(v>bv)bv=v; if(v>alpha)alpha=v; if(alpha>=beta)break;}
 e->key=key; e->key2=kb; e->val=bv; e->flag= bv<=a0?2:(bv>=beta?1:0);
 return bv;
}
int solve(uint64_t me,uint64_t op){ return negamax(me,op,-1000,1000);}
// sign-only solve (win/draw/loss) — much faster with null windows
int solve_wdl(uint64_t me,uint64_t op){ int v=negamax(me,op,-1,1); return v>0?1:(v<0?-1:0);}
void move_values(uint64_t me,uint64_t op,int *out){ uint64_t emp=FULL&~(me|op); int n=popc(me|op);
 for(int m=0;m<C;m++){ if(!((emp>>m)&1)){out[m]=-9999;continue;}
  uint64_t nm=me|(1ULL<<m); if(wins_with(nm,m)){out[m]=100-(n+1);continue;}
  out[m]=-negamax(op,nm,-1000,1000);} }
void move_wdl(uint64_t me,uint64_t op,int *out){ uint64_t emp=FULL&~(me|op);
 for(int m=0;m<C;m++){ if(!((emp>>m)&1)){out[m]=-9;continue;}
  uint64_t nm=me|(1ULL<<m); if(wins_with(nm,m)){out[m]=1;continue;}
  int v=-negamax(op,nm,-1,1); out[m]=v>0?1:(v<0?-1:0);} }
long long get_nodes(){return nodes;}

/* ===================== ORACLE CON LIMITE DE TIEMPO =====================
   Profundizacion iterativa alpha-beta con heuristica en las hojas. Cada iteracion
   termina o se aborta al vencer el plazo; se usa la mejor jugada de la ultima iteracion
   completa. Si la profundidad alcanza las casillas libres, la busqueda es exacta y para. */
#include <time.h>
static double deadline; static int aborted; static long long tnodes;
typedef struct { uint64_t key; uint64_t key2; int16_t val; int8_t flag; int8_t depth; } TT2E;
#define TT2BITS 22
static TT2E *tt2=0;
static double now(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int heur(uint64_t me,uint64_t op){ static const int W[6]={0,1,4,16,64,256}; int s=0;
 for(int i=0;i<nmasks;i++){uint64_t mk=masks[i]; int a=popc(mk&me), b=popc(mk&op);
   if(a&&!b) s+=W[a]; else if(b&&!a) s-=W[b];}
 s/=4; if(s>60)s=60; if(s<-60)s=-60; return s; }
static int search_d(uint64_t me,uint64_t op,int alpha,int beta,int depth){
 if((++tnodes & 1023)==0 && now()>deadline) aborted=1;
 if(aborted) return 0;
 uint64_t occ=me|op, emp=FULL&~occ; int n=popc(occ);
 if(!emp) return 0;
 for(int m=0;m<C;m++) if(((emp>>m)&1) && wins_with(me|(1ULL<<m),m)) return 100-(n+1);
 int thr=-1,nthr=0;
 for(int m=0;m<C;m++) if(((emp>>m)&1) && wins_with(op|(1ULL<<m),m)){ if(!nthr)thr=m; nthr++;}
 if(nthr>=2) return (popc(emp)>=2)? -(100-(n+2)) : 0;
 if(nthr==1){ if(popc(emp)==1) return 0; return -search_d(op,me|(1ULL<<thr),-beta,-alpha,depth);}  // jugada forzada: no gasta profundidad
 if(depth<=0) return heur(me,op);
 uint64_t key=canon(me,op)+1, kb=canon_op; TT2E *e=&tt2[hsh(key*0x9E3779B97F4A7C15ULL^kb)&((1ULL<<TT2BITS)-1)];
 if(e->key==key && e->key2==kb && e->depth>=depth){int v=e->val; if(e->flag==0) return v; if(e->flag==1&&v>=beta) return v; if(e->flag==2&&v<=alpha) return v;}
 int mv[36],sc[36],k2=0;
 for(int m=0;m<C;m++) if((emp>>m)&1){ int s=0;
   for(int i=0;i<ncm[m];i++){uint64_t mk=cellmasks[m][i];
     if(!(mk&op)){int c=popc(mk&me); s+= 1<<(3*c);} if(!(mk&me)){int c=popc(mk&op); s+= (1<<(3*c))*3/4;}}
   mv[k2]=m; sc[k2]=s; k2++;}
 for(int i=1;i<k2;i++){int m=mv[i],s=sc[i],j=i-1; while(j>=0&&sc[j]<s){mv[j+1]=mv[j];sc[j+1]=sc[j];j--;} mv[j+1]=m;sc[j+1]=s;}
 int a0=alpha,bv=-1000;
 for(int i=0;i<k2;i++){ int v=-search_d(op,me|(1ULL<<mv[i]),-beta,-alpha,depth-1); if(aborted) return 0;
   if(v>bv)bv=v; if(v>alpha)alpha=v; if(alpha>=beta)break;}
 e->key=key; e->key2=kb; e->val=bv; e->depth=depth; e->flag= bv<=a0?2:(bv>=beta?1:0);
 return bv;
}
/* devuelve la jugada; info[0]=profundidad completada, info[1]=valor, info[2]=1 si fue exacta */
int timed_move(uint64_t me,uint64_t op,double seconds,int *info){
 if(!tt2) tt2=calloc(1ULL<<TT2BITS,sizeof(TT2E));
 deadline=now()+seconds; aborted=0;
 uint64_t emp=FULL&~(me|op); int empties=popc(emp), best=-1, bestv=0, done=0, exact=0;
 int rootm[36],k=0; for(int m=0;m<C;m++) if((emp>>m)&1) rootm[k++]=m;
 for(int i=0;i<k;i++) if(wins_with(me|(1ULL<<rootm[i]),rootm[i])){ info[0]=1;info[1]=99;info[2]=1; return rootm[i]; }
 best=rootm[0];
 for(int d=1; d<=empties; d++){
   int bm=-1,bv=-1000,alpha=-1000;
   if(best>=0){ for(int i=0;i<k;i++) if(rootm[i]==best){rootm[i]=rootm[0];rootm[0]=best;break;} }
   for(int i=0;i<k;i++){ int v=-search_d(op,me|(1ULL<<rootm[i]),-1000,-alpha,d-1); if(aborted)break;
     if(v>bv){bv=v;bm=rootm[i];} if(v>alpha)alpha=v; }
   if(aborted) break;
   best=bm; bestv=bv; done=d;
   if(bv>=75||bv<=-75||d>=empties-1){ exact=1; break; }   // victoria/derrota demostrada o arbol completo
 }
 info[0]=done; info[1]=bestv; info[2]=exact; return best;
}
long long get_tnodes(){return tnodes;}

/* Busqueda alfa-beta de profundidad FIJA con heuristica en las hojas (rival de referencia). */
int depth_move(uint64_t me, uint64_t op, int depth, int *info){
  if(!tt2) tt2=calloc(1ULL<<TT2BITS,sizeof(TT2E));
  memset(tt2,0,(1ULL<<TT2BITS)*sizeof(TT2E));
  deadline=1e18; aborted=0;
  uint64_t emp=FULL&~(me|op); int best=-1,bv=-1000,alpha=-1000;
  int rootm[36],k=0; for(int m=0;m<C;m++) if((emp>>m)&1) rootm[k++]=m;
  for(int i=0;i<k;i++) if(wins_with(me|(1ULL<<rootm[i]),rootm[i])){ info[0]=99; return rootm[i]; }
  for(int i=0;i<k;i++){ int v=-search_d(op,me|(1ULL<<rootm[i]),-1000,-alpha,depth-1);
    if(v>bv){bv=v;best=rootm[i];} if(v>alpha)alpha=v; }
  info[0]=bv; return best;
}
