#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>

// Deterministic replay of an already frozen policy. Randomness is supplied by
// a NumPy-generated tape, which is shared by all compared policies.
extern "C" void replay_kernel(
    int M, int N, int B, int G, int C, int S, int R, int H, int mode,
    double stay, double initial_belief, double planning_review_cost,
    double actual_review_cost, double actual_switch_cost, double query_tolerance,
    const double* O, const double* K, const double* V, const double* Q,
    const uint8_t* feasible, const int16_t* T,
    const int8_t* regime, const int8_t* scenario, const int32_t* replicate,
    const int8_t* answer, double* detection, double* reviews,
    double* switches, double* brier, double* total,
    int8_t* trace_chart, uint8_t* trace_query, double* trace_prior,
    double* trace_posterior, double* trace_advantage, int trace) {
  auto ip = [G](double b, int &lo, int &hi, double &f) {
    double p = fmax(0.,fmin(1.,b))*(G-1);
    lo = int(floor(p)); hi = lo+1<G ? lo+1 : G-1; f=p-lo;
  };
  auto value = [&](int n, int m, int c, double b) {
    int lo,hi; double f; ip(b,lo,hi,f);
    size_t off = (((size_t)n*(B+1)+m)*(C+1)+c)*G;
    return (1-f)*V[off+lo]+f*V[off+hi];
  };
  auto predict = [stay](double b) {return 1-stay+(2*stay-1)*b;};
  for (int i=0;i<M;++i) {
    double b=initial_belief, det=0., nr=0., ns=0., br=0.;
    int m=B, previous=C;
    for(int k=0;k<N;++k) {
      int n=N-k, lo,hi; double f; ip(b,lo,hi,f);
      int c=0; double best=std::numeric_limits<double>::infinity();
      for(int cc=0;cc<C;++cc) if(feasible[cc]) {
        size_t off = ((((size_t)n*(B+1)+m)*(C+1)+previous)*C+cc)*G;
        double q=(1-f)*Q[off+lo]+f*Q[off+hi];
        if(q<best){best=q;c=cc;}
      }
      size_t j=(size_t)i*N+k;
      int sc=scenario[j], rr=replicate[j], y=answer[j];
      int t=T[((size_t)sc*C+c)*R+rr];
      int o=0;
      const double edges[5]={.05*H,.15*H,.35*H,.65*H,1.0*H};
      while(o<5 && t>edges[o]) ++o;
      size_t oo=((size_t)c*6+o)*2;
      double po=O[oo]*(1-b)+O[oo+1]*b;
      double post=O[oo+1]*b/po;
      bool query=false;
      double advantage=-std::numeric_limits<double>::infinity();
      if(n>1 && m>0 && mode==1) {
        double no=value(n-1,m,c,predict(post));
        double yes=planning_review_cost;
        for(int yy=0;yy<S+1;++yy) {
          size_t kk=(((size_t)c*6+o)*(S+1)+yy)*2;
          double poy=K[kk]*(1-b)+K[kk+1]*b;
          if(poy>0) {
            double py=K[kk+1]*b/poy;
            yes+=(poy/po)*value(n-1,m-1,c,predict(py));
          }
        }
        advantage=no-yes;
        query=advantage>query_tolerance;
      } else if(n>1 && m>0 && mode==2) {
        query=(k%6==0);
      }
      if(query) {
        size_t kk=(((size_t)c*6+o)*(S+1)+y)*2;
        double den=K[kk]*(1-b)+K[kk+1]*b;
        post=K[kk+1]*b/den;
        --m; nr+=1.;
      }
      bool changed=previous!=C && previous!=c;
      det+=fmin(double(t),double(H))/H;
      ns+=changed;
      br+=(post-regime[j])*(post-regime[j]);
      if(trace) {
        trace_chart[j]=(int8_t)c; trace_query[j]=(uint8_t)query;
        trace_prior[j]=b; trace_posterior[j]=post; trace_advantage[j]=advantage;
      }
      b=predict(post);previous=c;
    }
    detection[i]=det;reviews[i]=nr;switches[i]=ns;brier[i]=br/N;
    total[i]=det+nr*actual_review_cost+ns*actual_switch_cost;
  }
}
