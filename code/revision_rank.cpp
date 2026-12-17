#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

// Rank among the observations seen up to the current time. Coordinate
// compression changes only storage; Fenwick queries count past inserts only.
extern "C" void sequential_rank_scores(const double* x, double* scores,
                                        int paths, int horizon) {
    for (int r=0; r<paths; ++r) {
        const double* row=x+static_cast<long long>(r)*horizon;
        double* dest=scores+static_cast<long long>(r)*horizon;
        std::vector<double> keys(row,row+horizon);
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
        std::vector<int> tree(keys.size()+1,0);
        for (int j=0;j<horizon;++j) {
            int pos=std::lower_bound(keys.begin(),keys.end(),row[j])-keys.begin()+1;
            int less=0;
            for (int i=pos-1;i>0;i-=i&-i) less+=tree[i];
            // All simulated paths are continuous. Ties are deliberately not
            // given a distribution-free interpretation.
            const int t=j+1, rank=less+1;
            dest[j]=t==1 ? 0.0 : (rank-(t+1)*0.5)*std::sqrt(12.0/(t*t-1.0));
            for (int i=pos;i<(int)tree.size();i+=i&-i) tree[i]+=1;
        }
    }
}
