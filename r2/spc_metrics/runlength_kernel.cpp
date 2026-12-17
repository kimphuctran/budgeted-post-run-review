// Uncensored first-passage simulation for the R2 matched-null assay.
// Every path is continued until all requested limits are crossed. The only
// guard (10^8 observations) raises a failure rather than recording a cap as T.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

static inline double score_update(int chart, double x, int t,
                                  double &e, double &up, double &down) {
    if (chart==0) return std::abs(x);
    if (chart==1) {e=.9*e+.1*x; return std::abs(e)/std::sqrt(.1/1.9);}
    if (chart==2) {
        up=std::max(0.,up+x-.5); down=std::max(0.,down-x-.5);
        return std::max(up,down);
    }
    e=.85*e+.15*x; return std::abs(e)/std::sqrt(.15/1.85);
}

extern "C" int calibrate_grid(int chart, const double* limits, int levels,
                              int n, uint64_t seed, int* out) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> normal(0.,1.);
    for (int r=0;r<n;r++) {
        double e=0.,up=0.,down=0.; int level=0;
        for (int t=1;level<levels;t++) {
            if (t>100000000) return 1;
            double x;
            if (chart==3) {
                std::uniform_int_distribution<int> rank(1,t);
                x=t==1?0.:(rank(gen)-(t+1)/2.)*std::sqrt(12./(double(t)*t-1.));
            } else x=normal(gen);
            double s=score_update(chart,x,t,e,up,down);
            while (level<levels && s>limits[level]) out[(long long)level++*n+r]=t;
        }
    }
    return 0;
}

extern "C" int normal_lengths(double delta, const double* limits, int n,
                               uint64_t seed, int* out) {
    // The first three charts share Gaussian paths. Ranks are drawn separately
    // from their exact IID sequential-rank law, preserving every marginal.
    std::mt19937_64 gen(seed), rank_gen(seed^0x9E3779B97F4A7C15ULL);
    std::normal_distribution<double> normal(delta,1.);
    for (int r=0;r<n;r++) {
        double e=0.,up=0.,down=0.; bool done[3]={false,false,false}; int left=3;
        for (int t=1;left;t++) {
            if (t>100000000) return 1;
            double x=normal(gen);
            double scores[3];
            scores[0]=std::abs(x);
            e=.9*e+.1*x;scores[1]=std::abs(e)/std::sqrt(.1/1.9);
            up=std::max(0.,up+x-.5);down=std::max(0.,down-x-.5);
            scores[2]=std::max(up,down);
            for(int c=0;c<3;c++) if(!done[c]&&scores[c]>limits[c]) {
                out[(long long)c*n+r]=t;done[c]=true;left--;
            }
        }
        double q=0.;
        for (int t=1;;t++) {
            if (t>100000000) return 1;
            std::uniform_int_distribution<int> rank(1,t);
            double x=t==1?0.:(rank(rank_gen)-(t+1)/2.)*std::sqrt(12./(double(t)*t-1.));
            q=.85*q+.15*x;
            if(std::abs(q)/std::sqrt(.15/1.85)>limits[3]) {
                out[(long long)3*n+r]=t;break;
            }
        }
    }
    return 0;
}
