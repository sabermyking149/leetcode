#include <iostream>
#include <cmath>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <tuple>
#include <stack>
#include <functional>
#include <climits>
#include <iomanip>
#include <numeric>
#include "pub.h"

using namespace std;

void Monthly_Round_136_E()
{
    int n, m;
    int inf = 0x3f3f3f3f;
    string s;
    cin >> n >> m >> s;

    int i, j;
    vector<string> grid(n);
    for (i = 0; i < n; i++) {
        cin >> grid[i];
    }

    // 反向bfs, 3进制状态压缩
    // dist[i][j] - 从pos i 到达终点(m - 1, n - 1) 且pos处的字符串的三进制编码是j的最少步骤
    vector<vector<int>> dist(m * n, vector<int>(27, inf));
    queue<tuple<int, int, int>> q; // 距离 - 位置 - 三进制编码
    // 终点所有可能的三进制编码都可以
    for (j = 0; j < 27; j++) {
        dist[m * n - 1][j] = 0;
        q.push({0, m * n - 1, j});
    }

    vector<vector<int>> directions = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    vector<int> b(3);
    while (!q.empty()) {
        auto [d, pos, mask] = q.front();
        q.pop();
        if (dist[pos][mask] < d) {
            continue;
        }

        auto r = pos / m;
        auto c = pos % m;
        for (i = 0; i < 4; i++) {
            for (j = 1; j <= 3; j++) {
                auto nr = r + directions[i][0] * j;
                auto nc = c + directions[i][1] * j;

                if (nr < 0 || nr >= n || nc < 0 || nc >= m) {
                    continue;
                }
                auto npos = nr * m + nc;
                // 反向求n_mask: b[0] b[1] b[2] -> b[2] b[0] b[1]
                b[0] = mask % 3;
                b[1] = mask / 3 % 3;
                b[2] = mask / 9;
                auto n_mask = b[2] + b[0] * 3 + b[1] * 9;

                // n_mask -> mask 是否与移动步数矛盾
                char ch;
                if (j == 1) {
                    ch = n_mask % 3 + 'a';
                } else if (j == 2) {
                    ch = n_mask / 3 % 3 + 'a';
                } else {
                    ch = n_mask / 9 + 'a';
                }
                if (ch == grid[r][c] && dist[npos][n_mask] > d + 1) {
                    dist[npos][n_mask] = d + 1;
                    q.push({d + 1, npos, n_mask});
                }
            }
        }
    }
    int curMask = (s[0] - 'a') + (s[1] - 'a') * 3 + (s[2] - 'a') * 9;
    for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++) {
            if (dist[i * m + j][curMask] == inf) {
                cout << -1 << " ";
            } else {
                cout << dist[i * m + j][curMask] << " ";
            }
        }
        cout << "\n";
    }
}


void Round_160_E()
{
    int i, j;
    int n, len;
    int l, r;
    long long w;

    cin >> n;

    len = n * 2;
    vector<int> rightIdx(len + 1, -1);
    vector<long long> val(len + 1);
    for (i = 0; i < n; i++) {
        cin >> l >> r >> w;
        rightIdx[l] = r;
        val[l] = w;
    }

    long long inf = -1e16;

    // dp[l][r] - 端点[l, r] 构成最大权值
    vector<vector<long long>> dp(len +1, vector<long long>(len + 1, inf));

    auto dfs = [&](auto&& self, int i, int j) -> long long {
        if (i >= j) {
            return 0;
        }
        if (dp[i][j] != inf) {
            return dp[i][j];
        }
        // 不选左端点i
        long long ans = self(self, i + 1, j);
        // 选
        if (rightIdx[i] != -1 && rightIdx[i] <= j) {
            ans = max(ans, val[i] + self(self, rightIdx[i] + 1, j) + 
                      self(self, i + 1, rightIdx[i] - 1));
        }
        dp[i][j] = ans;
        return ans;
    };
    dfs(dfs, 1, len);
    cout << (dp[1][len] == inf ? 0 : dp[1][len]) << "\n";
}


void NOIP_2006_A()
{
    int i, k;
    int n;

    cin >> n;
    vector<long long> a(n);

    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    vector<long long> b = a;
    b.insert(b.end(), a.begin(), a.end());
    b.emplace_back(b[0]);

    int m = b.size();
    vector<vector<long long>> dp(m, vector<long long>(m, 0));

    int len, l, r;
    for (len = 2; len <= n; len++) {
        for (l = 0; l + len - 1 < m; l++) {
            r = l + len - 1;
            dp[l][r] = 0;
            for (k = l; k < r; k++) {
                dp[l][r] = max(dp[l][r], dp[l][k] + dp[k + 1][r] + b[l] * b[k + 1] * b[r + 1]);
            }
        }
    }

    long long ans = 0;
    for (i = 0; i < n; i++) {
        ans = max(ans, dp[i][i + n - 1]);
    }
    cout << ans << "\n";
}


void CACC_3_3()
{
    int i, j, k;
    int n;
    int maxVal, idx;
    const int mod = 998244353;

    cin >> n;

    vector<int> a(n);
    vector<vector<int>> b(n);

    maxVal = 0;
    idx = -1;
    for (i = 0; i < n; i++) {
        cin >> a[i];
        if (maxVal < a[i]) {
            maxVal = a[i];
            idx = i;
        }
        auto t = a[i];
        while (t) {
            b[i].emplace_back(t);
            t >>= 1;
        }
    }

    // 从最大值找第一个公共相等值
    bool find = false;
    vector<int> c(n, 0); // 第一次达到相等时每个数除以2的次数
    int sum, cur, d;

    sum = cur = d = 0;
    for (k = 0; k < b[idx].size(); k++) {
        sum = 0;
        for (i = 0; i < n; i++) {
            find = false;
            for (j = 0; j < b[i].size(); j++) {
                if (b[i][j] == b[idx][k]) {
                    find = true;
                    sum += j;
                    c[i] = j;
                    d = b[i].size() - 1 - j;
                    cur = b[i][j];
                    break;
                } else if (b[i][j] < b[idx][k]) {
                    find = false;
                    break;
                }
            }
            if (find == false) {
                break;
            }
        }
        if (find) {
            break;
        }
    }

    if (sum == 0) { // 一开始都相等
        cout << 0 << "\n";
        return;
    }

    // a + b + c + ... = x; 总组合数 = x! / a! / b! / c! / ...
    // 准备逆元
    auto tol = sum + n * d;

    vector<long long> fact(tol + 1);
    fact[0] = 1;
    for (i = 1; i <= tol; i++) {
        fact[i] = fact[i - 1] * i % mod;
    }

    vector<long long> inv(tol + 1); // 阶乘逆元
    inv[tol] = FastPow(fact[tol], mod - 2, mod); // 费马小定理
    for (i = tol - 1; i >= 0; i--) {
        inv[i] = inv[i + 1] * (i + 1) % mod;
    }

    vector<long long> ret; // 存储每一次达到不可操作状态方案数
    while (cur) {
        auto t = fact[sum];
        for (i = 0; i < n; i++) {
            t = t * inv[c[i]] % mod;
        }
        // 减去非法方案
        int len = ret.size();
        for (i = 0; i < len; i++) {
            t = (t + mod - ret[i] * fact[(len - i) * n] % mod * FastPow(inv[len - i], n, mod) % mod) % mod;
        }
        ret.emplace_back(t);

        sum += n;
        for (i = 0; i < n; i++) {
            c[i]++;
        }
        cur >>= 1;
    }

    long long ans = accumulate(ret.begin(), ret.end(), 0ll);
    cout << ans % mod << "\n";
}