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
#include <bitset>
#include "pub.h"

using namespace std;

void ABC_346_D()
{
    int n, i, cost;
    string s;

    cin >> n >> s;
    vector<int> costs(n);
    for (i = 0; i < n; i++) {
        cin >> cost;
        costs[i] = cost;
    }
    vector<vector<vector<long long>>> dp(n, vector<vector<long long>>(2, vector<long long>(2, LLONG_MAX)));
    // dp[i][0][0] - 第i位不改变且当前连续字符字段个数为0的最小花费
    dp[0][0][0] = 0;
    dp[0][1][0] = costs[0];
    for (i = 1; i < n; i++) {
        if (s[i] == s[i - 1]) {
            dp[i][0][0] = dp[i - 1][1][0];
            dp[i][0][1] = min(dp[i - 1][0][0], dp[i - 1][1][1]);
            dp[i][1][0] = dp[i - 1][0][0] + costs[i];
            dp[i][1][1] = min(dp[i - 1][1][0], dp[i - 1][0][1]) + costs[i];
        } else {
            dp[i][0][0] = dp[i - 1][0][0];
            dp[i][0][1] = min(dp[i - 1][1][0], dp[i - 1][0][1]);
            dp[i][1][0] = dp[i - 1][1][0] + costs[i];
            dp[i][1][1] = min(dp[i - 1][0][0], dp[i - 1][1][1]) + costs[i];
        }
    }
    long long ans = min(dp[n - 1][0][1], dp[n - 1][1][1]);
    cout << ans << endl;
}


void ARC_175_B()
{
    int i;
    long long n, a, b;
    long long ans;
    string s;

    cin >> n >> a >> b;
    cin >> s;

    int left, right;
    int len = s.size();

    left = right = 0;
    for (i = 0; i < len; i++) {
        if (s[i] == '(') {
            left++;
        } else {
            if (left > 0) {
                left--;
            } else {
                right++;
            }
        }
    }
    long long small = min(right, left);
    long long big = max(right, left);
    long long swap = (small + 1) / 2;
    long long ts, tb, cost;

    ans = LLONG_MAX;
    for (i = 0; i <= swap; i++) {
        if (small - i * 2 >= 0) {
            ts = small - i * 2;
            tb = big - i * 2;
        } else {
            ts = 0;
            tb = big - small;
        }
        cost = i * a + ((ts + 1) / 2 + (tb + 1) / 2) * b;
        ans = min(ans, cost);
    }
    cout << ans << endl;
}


void ABC_347_C()
{
    int i;
    int n;
    int a, b;

    cin >> n >> a >> b;

    vector<int> d(n);
    int weekLen = a + b;
    for (i = 0; i < n; i++) {
        cin >> d[i];
        d[i] %= weekLen;
    }
    sort(d.begin(), d.end());
    if (d[n - 1] - d[0] + 1 <= a) {
        cout << "Yes" << endl;
        return;
    }
    // 工作日在中间
    // 2 5 5
    // 1 7
    for (i = 1; i < n; i++) {
        if (d[i] - d[i - 1] > b) {
            cout << "Yes" << endl;
            return;
        }
    }
    cout << "No" << endl;
}


void ABC_347_D()
{
    int a, b;
    int i, j, k;
    int cnt0, cnt1;
    unsigned long long c, n;

    cin >> a >> b >> c;

    n = c;
    cnt0 = cnt1 = 0;
    while (n) {
        if (n % 2 == 1) {
            cnt1++;
        } else {
            cnt0++;
        }
        n >>= 1;
    }

    int same = (a + b - cnt1) / 2;
    int distinctA = a - same;
    int distinctB = b - same;

    // cout << same << distinctA << endl;
    if (a + b < cnt1 || abs(a - b) > cnt1) {
        cout << "-1" << endl;
        return;
    }
    // construct
    unsigned long long A, B;
    bool f;

    j = i = 0;
    A = B = 0;
    if (same >= cnt0) {
        f = true;
    } else {
        k = cnt0 - same;
        f = false;
    }
    while (1) {
        if (distinctA == 0 && distinctB == 0 && same == 0) {
            break;
        }
        if ((c & 1ull << i) == 1ull << i) {
            if (distinctA > 0) {
                A += 1ull << i;
                distinctA--;
            } else {
                B += 1ull << i;
                distinctB--;
            }
        } else {
            if (same > 0) {
                if (f) {
                    A += 1ull << i;
                    B += 1ull << i;
                    same--;
                } else {
                    j++;
                    if (j > k) {
                        A += 1ull << i;
                        B += 1ull << i;
                        same--;
                    }
                }
            }
        }
        i++;
        // 超过ull范围
        if (i > 63) {
            cout << "-1" << endl;
            return;
        }
    }
    cout << A << " " << B << endl;
}


void ABC_348_D()
{
    int i, j;
    int h, w;
    int n;
    int r, c, p;
    int S, T;

    unordered_map<int, int> energy;
    vector<vector<int>> directions = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};

    cin >> h >> w;

    vector<vector<char>> grid(h, vector<char>(w, '.'));
    vector<vector<int>> cur_energy(h, vector<int>(w, -1));
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            cin >> grid[i][j];
            if (grid[i][j] == 'S') {
                S = i * w + j;
            }
            if (grid[i][j] == 'T') {
                T = i * w + j;
            }
        }
    }
    cin >> n;
    // 二维转一维
    for (i = 0; i < n; i++) {
        cin >> r >> c >> p;
        energy[(r - 1) * w + c - 1] = p;
    }
    if (energy.count(S) == 0) {
        cout << "No" << endl;
        return;
    }
    queue<tuple<int, int, unordered_map<int, int>&>> q;

    q.push({S, 0, energy});
    while (!q.empty()) {
        auto cur = q.front();
        q.pop();
        // printf ("{%d %d} = %d\n", front.first / w, front.first % w, front.second);
        if (get<0>(cur) == T) {
            cout << "Yes" << endl;
            return;
        }
        if (cur_energy[get<0>(cur) / w][get<0>(cur) % w] > get<1>(cur)) {
            continue;
        }
        if (get<2>(cur).count(get<0>(cur)) == 1) {
            if (get<1>(cur) >= get<2>(cur)[get<0>(cur)]) {
                cur_energy[get<0>(cur) / w][get<0>(cur) % w] = get<1>(cur);
            } else {
                cur_energy[get<0>(cur) / w][get<0>(cur) % w] = get<2>(cur)[get<0>(cur)];
                get<2>(cur).erase(get<0>(cur));
            }
        } else {
            cur_energy[get<0>(cur) / w][get<0>(cur) % w] = get<1>(cur);
        }
        if (cur_energy[get<0>(cur) / w][get<0>(cur) % w] == 0) {
            continue;
        }
        for (i = 0; i < 4; i++) {
            auto nh = get<0>(cur) / w + directions[i][0];
            auto nw = get<0>(cur) % w + directions[i][1];
            if (nh < 0 || nh >= h || nw < 0 || nw >= w || grid[nh][nw] == '#') {
                continue;
            }
            if (cur_energy[get<0>(cur) / w][get<0>(cur) % w] - 1 > cur_energy[nh][nw]) {
                cur_energy[nh][nw] = cur_energy[get<0>(cur) / w][get<0>(cur) % w] - 1;
                q.push({nh * w + nw, cur_energy[nh][nw], get<2>(cur)});
            }
        }
    }
    cout << "No" << endl;
}


void ABC_350_D()
{
    int i;
    int N, M;
    int n1, n2;
    int cnt, e;
    unordered_map<int, unordered_set<int>> edges;
    unordered_map<int, int> um;

    cin >> N >> M;
    for (i = 0; i < M; i++) {
        cin >> n1 >> n2;
        edges[n1].emplace(n2);
        edges[n2].emplace(n1);
        um[n1]++;
    }

    vector<bool> visited(N + 1, false);
    function<void (unordered_map<int, unordered_set<int>>&, int, int, int&, int&)> dfs = 
        [&dfs, &visited, &um](unordered_map<int, unordered_set<int>>& edges, int cur, int parent, int& cnt, int& e) {
        if (visited[cur]) {
            return;
        }
        visited[cur] = true;
        cnt++;
        e += um[cur];
        if (edges.count(cur)) {
            for (auto it : edges[cur]) {
                if (it != parent) {
                    dfs(edges, it, cur, cnt, e);
                }
            }
        }
    };
    long long ans = 0;
    for (i = 1; i <= N; i++) {
        if (visited[i] == false) {
            e = cnt = 0;
            dfs(edges, i, -1, cnt, e);
            ans += (long long)(cnt - 1) * cnt / 2 - e;
        }
    }
    cout << ans << endl;
    return;
}


void ABC_351_D()
{
    int i, j;
    int H, W;
    // 原本用的是unordered系列, 几近超时, 可预计测试数据中专门构造了哈希冲突的数据
    set<int> dangerZone;
    cin >> H >> W;

    vector<vector<char>> grid(H, vector<char>(W, ' '));
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            cin >> grid[i][j];
        }
    }
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            if (grid[i][j] == '#') {
                // 相邻四格都为dangerZone;
                if (i - 1 >= 0 && grid[i - 1][j] == '.') {
                    dangerZone.emplace((i - 1) * W + j);
                }
                if (i + 1 < H && grid[i + 1][j] == '.') {
                    dangerZone.emplace((i + 1) * W + j);
                }
                if (j - 1 >= 0 && grid[i][j - 1] == '.') {
                    dangerZone.emplace(i * W + j - 1);
                }
                if (j + 1 < W && grid[i][j + 1] == '.') {
                    dangerZone.emplace(i * W + j + 1);
                }
            }
        }
    }

    vector<vector<bool>> visited(H, vector<bool>(W, false));
    set<int> visitedDangerZone;

    auto dfs = [&visited, &visitedDangerZone, &dangerZone](auto&& self,
        vector<vector<char>>& grid, int row, int col, int& cnt) {

        int i;
        int pos;
        int H, W;
        int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};

        H = grid.size();
        W = grid[0].size();
        pos = row * W + col;
        if (dangerZone.count(pos)) {
            if (visitedDangerZone.count(pos) == 0) {
                visitedDangerZone.emplace(pos);
                cnt++;
            }
            return;
        }
        visited[row][col] = true;
        cnt++;
        for (i = 0; i < 4; i++) {
            auto nr = row + directions[i][0];
            auto nc = col + directions[i][1];
            if (nr < 0 || nr >= H || nc < 0 || nc >= W || grid[nr][nc] != '.' || visited[nr][nc]) {
                continue;
            }
            self(self, grid, nr, nc, cnt);
        }
    };
    int cnt;
    int ans = 1;
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            if (visited[i][j] == false && grid[i][j] == '.' && 
                dangerZone.count(i * W + j) == 0) {
                cnt = 0;
                visitedDangerZone.clear();
                dfs(dfs, grid, i, j, cnt);
                ans = max(ans, cnt);
                // cout << cnt << endl;
            }
        }
    }
    cout << ans << endl;
    return;
}


void ABC_353_D()
{
    int i;
    int n;
    int mod = 998244353;
    unordered_map<int, int> bits;
    cin >> n;

    vector<int> v(n);
    for (i = 0; i < n; i++) {
        cin >> v[i];
        bits[v[i]] = to_string(v[i]).size();
    }

    vector<unsigned long long> prefixSum(n, 0);
    vector<unsigned long long> prefixBitSum(n, 0);

    for (i = n - 1; i >= 1; i--) {
        if (i == n - 1) {
            prefixSum[i] = v[i];
            prefixBitSum[i] = pow(10, bits[v[i]]);
        } else {
            prefixSum[i] = (v[i] + prefixSum[i + 1]) % mod;
            prefixBitSum[i] = 
                (static_cast<unsigned long long>(pow(10, bits[v[i]])) + prefixBitSum[i + 1]) % mod;
        }
    }

    unsigned long long ans = 0;
    for (i = 0; i < n - 1; i++) {
        ans = (ans + prefixSum[i + 1] + (prefixBitSum[i + 1] * v[i]) % mod) % mod;
    }
    cout << ans << endl;
    return;
}


// 搜索迷宫可以n次穿墙的可行方法,但效率低
void ARC_177_C()
{
    int i, j;
    int n;

    cin >> n;

    vector<vector<char>> grid(n, vector<char>(n, ' '));
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            cin >> grid[i][j];
        }
    }
    char sign;
    int endRow, endCol;

    function<void (vector<vector<vector<char>>>&, int, int, int, int, bool&)> dfs = 
        [&dfs, &sign, &endRow, &endCol](vector<vector<vector<char>>>& allgrid, int row, int col, 
        int canChange, int cnt, bool& canReach) {

        if (canReach) {
            return;
        }
        if (row == endRow && col == endCol) {
            canReach = true;
            return;
        }

        int i;
        int n = allgrid[0].size();
        int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};

        allgrid[cnt][row][col] = 'A';
        for (i = 0; i < 4; i++) {
            auto nr = row + directions[i][0];
            auto nc = col + directions[i][1];
            if (nr < 0 || nr >= n || nc < 0 || nc >= n) {
                continue;
            }
            if (allgrid[cnt][nr][nc] == sign) {
                dfs(allgrid, nr, nc, canChange, cnt, canReach);
            } else {
                if (canChange > 0) {
                    // allgrid[cnt + 1] = allgrid[cnt];
                    dfs(allgrid, nr, nc, canChange - 1, cnt + 1, canReach);
                }
            }
        }
    };

    int left, right, mid;
    int cnt1, cnt2;
    bool canReach = false;
    vector<vector<vector<char>>> allgrid; // allgrid[k] - 打破k面墙的grid图

    for (i = 0; i < n * 2; i++) {
        allgrid.emplace_back(grid);
    }

    left = 0;
    right = n * 2 - 1;
    while (left <= right) {
        mid = (right - left) / 2 + left;
        sign = 'R';
        endRow = endCol = n - 1;
        canReach = false;

        auto t = allgrid;
        dfs(t, 0, 0, mid, 0, canReach);
        if (canReach) {
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    cnt1 = left;

    left = 0;
    right = n * 2 - 1;
    while (left <= right) {
        mid = (right - left) / 2 + left;
        sign = 'B';
        endRow = 0;
        endCol = n - 1;
        canReach = false;

        auto t = allgrid;
        dfs(t, n - 1, 0, mid, 0, canReach);
        if (canReach) {
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    cnt2 = left;

    cout << cnt1 + cnt2 << endl;
    return;
}
// 采用dijstra
int dij(vector<vector<char>>& grid, pair<int, int> start, pair<int, int> end, char sign)
{
    int i;
    int n = grid.size();
    int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    int ans;
    // dist[i][j] - 从(0, 0)到(i, j)最少经过异色方块
    vector<vector<int>> dist(n, vector<int>(n, 0x3f3f3f3f));
    queue<pair<pair<int, int>, int>> q;

    if (grid[start.first][start.second] != sign) {
        q.push({start, 1});
    } else {
        q.push({start, 0});
    }
    ans = 0x3f3f3f3f;
    while (q.size()) {
        auto p = q.front();
        q.pop();
        if (dist[p.first.first][p.first.second] < p.second) {
            continue;
        }
        dist[p.first.first][p.first.second] = p.second;
        if (p.first == end) {
            ans = min(ans, p.second);
        }
        for (i = 0; i < 4; i++) {
            auto row = p.first.first + directions[i][0];
            auto col = p.first.second + directions[i][1];
            if (row < 0 || row >= n || col < 0 || col >= n) {
                continue;
            }
            if (p.second + (grid[row][col] == sign ? 0 : 1) < dist[row][col]) {
                dist[row][col] = p.second + (grid[row][col] == sign ? 0 : 1);
                q.push({{row, col}, dist[row][col]});
            }
        }
    }
    return ans;
}
void ARC_177_C_1()
{
    int i, j;
    int n, cnt1, cnt2;

    cin >> n;

    vector<vector<char>> grid(n, vector<char>(n, ' '));
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            cin >> grid[i][j];
        }
    }

    cnt1 = dij(grid, {0, 0}, {n - 1, n - 1}, 'R');
    cnt2 = dij(grid, {n - 1, 0}, {0, n - 1}, 'B');

    cout << cnt1 + cnt2 << endl;
    return;
}


// 恶心人的输入格式
void ABC_356_C()
{
    int i, j, p;
    int N, M, K;
    int cnt, t;
    int c, a;
    char r;
    bool conflict = false;

    cin >> N >> M >> K;

    vector<vector<bool>> keys(1 << N, vector<bool>(N, false));

    cnt = 0;
    for (i = 0; i < (1 << N); i++) {
        j = 0;
        t = i;
        while (j < N) {
            keys[i][j] = t % 2;
            t /= 2;
            j++;
        }
    }
    vector<vector<int>> conditions(M);
    for (i = 0; i < M; i++) {
        cin >> c;
        for (j = 0; j < c; j++) {
            cin >> a;
            conditions[i].emplace_back(a);
        }
        cin >> r;
        if (r == 'o') {
            conditions[i].emplace_back(1);
        } else {
            conditions[i].emplace_back(0);
        }
    }

    for (i = 0; i < keys.size(); i++) {
        conflict = false;
        for (j = 0; j < M; j++) {
            t = 0;
            for (p = 0; p < conditions[j].size() - 1; p++) {
                if (keys[i][conditions[j][p] - 1]) {
                    t++;
                }
            }
            auto res = conditions[j][p];
            if ((t >= K && res == 0) || (t < K && res == 1)) {
                conflict = true;
                break;
            }
        }
        if (!conflict) {
            cnt++;
        }
    }
    cout << cnt << endl;
}


void ABC_356_D()
{
    int i;
    int mod = 998244353;
    unsigned long long N, M;
    unsigned long long d, r, ans;

    cin >> N >> M;

    ans = 0;
    for (i = 0; i < 60; i++) {
        if ((M & (1ull << i)) == (1ull << i)) {
            d = N / (1ull << (i + 1));
            r = N % (1ull << (i + 1));
            ans = (ans + d * (1ull << i) + (r > (1ull << i) - 1 ? r - (1ull << i) + 1 : 0)) % mod;
        }
    }
    cout << ans << endl;
}


void ABC_357_C()
{
    int N;

    cin >> N;

    function<vector<string> (int, int)> CreateCarpet = [&CreateCarpet](int n, int color) {
        vector<string> ans;
        string t;
        if (n == 0) {
            if (color == 1) {
                t = "#";
                ans.emplace_back(t);
                return ans;
            }
            t = ".";
            ans.emplace_back(t);
            return ans;
        }
        vector<string> a = CreateCarpet(n - 1, color);
        // vector<string> b = CreateCarpet(n - 1, 1 - color);
        int size = a.size();

        ans.resize(size * 3);

        int i;
        for (i = 0; i < size; i++) {
            ans[i] = a[i] + a[i] + a[i];
        }
        int len = a[0].size();
        t.append(len, '.');
        for (i = size; i < size * 2; i++) {
            ans[i] = a[i - size] + t + a[i - size];
        }
        for (i = size * 2; i < size * 3; i++) {
            ans[i] = a[i - size * 2] + a[i - size * 2] + a[i - size * 2];
        }

        return ans;
    };

    int i;
    vector<string> ans = CreateCarpet(N, 1);
    int n = ans.size();

    for (i = 0; i < n; i++) {
        cout << ans[i] << endl;
    }
}


void ABC_364_E()
{
    int i, j, k;
    int n;
    int a, b;
    int x, y;
    int ans = 0;

    cin >> n >> x >> y;

    vector<vector<int>> dishes(n, vector<int>(2));
    for (i = 0; i < n; i++) {
        cin >> a >> b;
        dishes[i] = {a, b};
    }

    // dp[i][j][k] - 前i个物品选j个的x值对应的最小y值
    vector<vector<vector<int>>> dp(n + 1, vector<vector<int>>(n + 1, vector<int>(x + 1, 0x3f3f3f3f)));
    dp[0][0][0] = 0;
    for (i = 1; i <= n; i++) {
        for (j = 0; j <= i; j++) {
            if (j == 0) {
                dp[i][j][0] = 0;
                continue;
            }
            for (k = 1; k <= x; k++) {
                // 全选完
                if (j == i) {
                    if (k >= dishes[i - 1][0]) {
                        dp[i][j][k] = dp[i - 1][j - 1][k - dishes[i - 1][0]] + dishes[i - 1][1];
                    }
                    if (dp[i][j][k] <= y) {
                        ans = max(ans, j);
                    }
                    continue;
                }
                // 不全选完, 2种情况, 不选第i个; 选第i个
                dp[i][j][k] = min(dp[i][j][k], dp[i - 1][j][k]);
                if (k >= dishes[i - 1][0]) {
                    auto t = dp[i - 1][j - 1][k - dishes[i - 1][0]] + dishes[i - 1][1];
                    if (t <= y) {
                        dp[i][j][k] = min(dp[i][j][k], t);
                    }
                }
                if (dp[i][j][k] <= y) {
                    ans = max(ans, j);
                }
            }
        }
    }
    if (ans != n) {
        ans++;
    }
    cout << ans << endl;
}


void ABC_365_E()
{
    int i;
    int n;

    cin >> n;

    vector<int> a(n);
    for (i = 0; i < n; i++) {
        cin >> a[i];
    }
}


// 三维前缀和
void ABC_366_D()
{
    int i, j, k;
    int n;

    cin >> n;

    int cube[101][101][101] = {0};
    int prefix[101][101][101] = {0};
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= n; j++) {
            for (k = 1; k <= n; k++) {
                cin >> cube[i][j][k];
                prefix[i][j][k] = cube[i][j][k] + 
                                  prefix[i - 1][j][k] +
                                  prefix[i][j - 1][k] -
                                  prefix[i - 1][j - 1][k] +
                                  prefix[i][j][k - 1] -
                                  prefix[i - 1][j][k - 1] -
                                  prefix[i][j - 1][k - 1] +
                                  prefix[i - 1][j - 1][k - 1];
            }
        }
    }

    int q;

    cin >> q;

    int Lx, Rx, Ly, Ry, Lz, Rz;
    int ret;
    vector<int> ans;
    for (i = 0; i < q; i++) {
        cin >> Lx >> Rx >> Ly >> Ry >> Lz >> Rz;
        ret = prefix[Rx][Ry][Rz] -
              prefix[Lx - 1][Ry][Rz] -
              prefix[Rx][Ly - 1][Rz] +
              prefix[Lx - 1][Ly - 1][Rz] -
              prefix[Rx][Ry][Lz - 1] +
              prefix[Lx - 1][Ry][Lz - 1] +
              prefix[Rx][Ly - 1][Lz - 1] -
              prefix[Lx - 1][Ly - 1][Lz - 1];
        ans.emplace_back(ret);
    }
    for (auto a : ans) {
        cout << a << endl;
    }
}


void ABC_370_D()
{
    int i, j, k;
    int h, w, q;

    cin >> h >> w >> q;

    int remain = h * w;
    //vector<int> walls(remain, 1);
    vector<int> walls;
    vector<set<int>> rows(h);
    vector<set<int, greater<int>>> rows_r(h);
    vector<set<int>> cols(w);
    vector<set<int, greater<int>>> cols_r(w);

    walls.assign(remain, 1);
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            rows[i].emplace(j);
            rows_r[i].emplace(j);
            cols[j].emplace(i);
            cols_r[j].emplace(i);
        }
    }

    int r, c;

    for (k = 0; k < q; k++) {
        cin >> r >> c;
        if (walls[(r - 1) * w + c - 1]) {
            remain--;
            walls[(r - 1) * w + c - 1] = 0;
            rows[r - 1].erase(c - 1);
            rows_r[r - 1].erase(c - 1);
            cols[c - 1].erase(r - 1);
            cols_r[c - 1].erase(r - 1);
        } else {
            auto it = rows[r - 1].upper_bound(c - 1);
            if (it != rows[r - 1].end()) {
                walls[(r - 1) * w + *it] = 0;
                rows[r - 1].erase(*it);
                rows_r[r - 1].erase(*it);
                cols[*it].erase(r - 1);
                cols_r[*it].erase(r - 1);
                remain--;
            }

            it = rows_r[r - 1].upper_bound(c - 1);
            if (it != rows_r[r - 1].end()) {
                walls[(r - 1) * w + *it] = 0;
                rows[r - 1].erase(*it);
                rows_r[r - 1].erase(*it);
                cols[*it].erase(r - 1);
                cols_r[*it].erase(r - 1);
                remain--;
            }

            it = cols[c - 1].upper_bound(r - 1);
            if (it != cols[c - 1].end()) {
                walls[*it * w + c - 1] = 0;
                cols[c - 1].erase(*it);
                cols_r[c - 1].erase(*it);
                rows[*it].erase(c - 1);
                rows_r[*it].erase(c - 1);
                remain--;
            }

            it = cols_r[c - 1].upper_bound(r - 1);
            if (it != cols_r[c - 1].end()) {
                walls[*it * w + c - 1] = 0;
                cols[c - 1].erase(*it);
                cols_r[c - 1].erase(*it);
                rows[*it].erase(c - 1);
                rows_r[*it].erase(c - 1);
                remain--;
            }
        }
        // cout << remain << endl;
    }
    cout << remain << endl;
}


// 从后往前单调递减栈
void ABC_372_D()
{
    int i;
    int n;
    stack<int> st;
    vector<int> ans;

    cin >> n;

    vector<int> h(n);
    for (i = 0; i < n; i++) {
        cin >> h[i];
    }
    for (i = n - 1; i >= 0; i--) {
        if (st.empty()) {
            ans.emplace_back(0);
            st.push(i);
            continue;
        }
        auto idx = st.top();
        ans.emplace_back(st.size());
        if (h[idx] > h[i]) {
            st.push(i);
            continue;
        }
        while (h[idx] <= h[i]) {
            st.pop();
            if (st.empty()) {
                break;
            }
            idx = st.top();
        }
        st.push(i);
    }
    reverse(ans.begin(), ans.end());
    for (i = 0; i < ans.size(); i++) {
        cout << ans[i] << (i == n - 1 ? "\n" : " ");
    }
}


void ABC_373_D()
{
    int i;
    int n, m;
    int from, to;
    long long w;

    cin >> n >> m;

    vector<vector<pair<int, long long>>> edgesWithWeight(n + 1);
    for (i = 0; i < m; i++) {
        cin >> from >> to >> w;
        edgesWithWeight[from].push_back({to, w});
        // 加上反向边和对应负权重方便dfs遍历
        edgesWithWeight[to].push_back({from, -w});
    }

    vector<long long> dist(n + 1, LLONG_MIN);
    function<void (int)> dfs = [&dfs, &edgesWithWeight, &dist](int cur) {
        for (auto it : edgesWithWeight[cur]) {
            if (dist[it.first] == LLONG_MIN) {
                dist[it.first] = dist[cur] + it.second;
                dfs(it.first);
            }
        }
    };
    for (i = 1; i <= n; i++) {
        if (dist[i] == LLONG_MIN) {
            dist[i] = 0;
            dfs(i);
        }
    }
    for (i = 1; i <= n; i++) {
        cout << dist[i] << (i == n ? "\n" : " ");
    }
}


void ABC_374_D()
{
    int i, j, k;
    int N;
    double S, T;

    cin >> N >> S >> T;
    vector<vector<double>> pos(N, vector<double>(4));

    for (i = 0; i < N; i++) {
        for (j = 0; j < 4; j++) {
            cin >> pos[i][j];
        }
    }
    vector<vector<int>> permutation;
    vector<int> record(N);
    vector<int> visited(N, false);
    function <void (int)> GeneratePermutation = [&GeneratePermutation, &record, &permutation, &visited](int idx) {
        if (idx == record.size()) {
            permutation.emplace_back(record);
            return;
        }
        int i;
        for (i = 0; i < record.size(); i++) {
            if (visited[i] == false) {
                visited[i] = true;
                record[idx] = i + 1;
                GeneratePermutation(idx + 1);
                visited[i] = false;
            }
        }
    };
    GeneratePermutation(0);
    /*for (auto per : permutation) {
        for (auto p : per) cout << p << " ";
        cout << endl;
    }*/

    auto getDist = [](double a, double b, double c , double d) {
        return sqrt((c - a) * (c - a) + (d - b) * (d - b));
    };

    double emittingTime = 0;
    for (auto p : pos) {
        emittingTime += getDist(p[0], p[1], p[2], p[3]) / T;
    }
    double ans = 0x3f3f3f3f * 1.0;
    double notEmittingTime;
    vector<int> bits(N);
    vector<double> curPos(2);
    for (i = 0; i < permutation.size(); i++) {
        for (k = 0; k < (1 << N); k++) {
            auto t = k;
            j = 0;
            bits.assign(N, 0);
            while (t) {
                bits[j] = t % 2;
                t /= 2;
                j++;
            }
            notEmittingTime = 0;
            curPos.assign(2, 0.0);
            for (j = 0; j < N; j++) {
                if (bits[j] == 0) {
                    notEmittingTime += getDist(curPos[0], curPos[1], pos[permutation[i][j] - 1][0], pos[permutation[i][j] - 1][1]) / S;
                    curPos[0] = pos[permutation[i][j] - 1][2];
                    curPos[1] = pos[permutation[i][j] - 1][3];
                } else {
                    notEmittingTime += getDist(curPos[0], curPos[1], pos[permutation[i][j] - 1][2], pos[permutation[i][j] - 1][3]) / S;
                    curPos[0] = pos[permutation[i][j] - 1][0];
                    curPos[1] = pos[permutation[i][j] - 1][1];
                }
            }
            ans = min(ans, emittingTime + notEmittingTime);
        }
    }
    cout << setprecision(16) << ans << endl;
}


void ABC_375_C()
{
    int i;
    int n;

    cin >> n;
    vector<string> grid(n);

    for (i = 0; i < n; i++) {
        cin >> grid[i];
    }

    // 坐标变换 [x, y] -> [y, N - 1 - x] -> [N - 1 - x, N - 1 - y] -> [N - 1 - y, x]
    auto rotateEdge = [&grid](int r, int cnt) {
        cnt %= 4;
        if (cnt == 0) {
            return;
        }

        int j;
        int n = grid.size();

        while (cnt) {
            for (j = r; j < n - 1 - r; j++) {
                auto top = grid[r][j];
                grid[r][j] = grid[n - 1 - j][r];
                grid[n - 1 - j][r] = grid[n - 1 - r][n - 1 - j];
                grid[n - 1 - r][n - 1 - j] = grid[j][n - 1 - r];
                grid[j][n - 1 - r] = top;
            }
            cnt--;
        }
    };

    for (i = 0; i < n / 2; i++) {
        rotateEdge(i, i + 1);
    }
    for (auto g : grid) {
        cout << g << endl;
    }
}


void ABC_375_D()
{
    int i;
    int n;
    string s;

    cin >> s;

    n = s.size();
    vector<int> chIdx(26, -1);
    vector<int> cnt(26, 0);
    vector<long long> sum(26, 0);
    long long ans = 0;
    for (i = 0; i < n; i++) {
        if (chIdx[s[i] - 'A'] == -1) {
            chIdx[s[i] - 'A'] = i;
            cnt[s[i] - 'A']++;
        } else {
            auto idx = chIdx[s[i] - 'A'];
            sum[s[i] - 'A'] += (i - idx) * static_cast<long long>(cnt[s[i] - 'A']);  
            ans += sum[s[i] - 'A'] - cnt[s[i] - 'A'];
            cnt[s[i] - 'A']++;
            chIdx[s[i] - 'A'] = i;
        }
    }
    cout << ans << endl;
}


// 有向图包含某节点的最小环
void ABC_376_D()
{
    int i;
    int n, m;
    int from, to;
    int INF = 0x3f3f3f3f;

    cin >> n >> m;

    vector<vector<pair<int, int>>> edgeWithWeight(n + 1);
    // 权重记为1
    for (i = 0; i < m; i++) {
        cin >> from >> to;
        edgeWithWeight[from].push_back({to, 1});
    }

    vector<int> dist(n + 1, INF);
    queue<pair<int, int>> q;

    // 用dijkstra间接求最小环
    q.push({1, 0});
    while (q.size()) {
        auto t = q.front();
        q.pop();

        if (dist[t.first] < t.second) {
            continue;
        }
        dist[t.first] = t.second;
        for (auto it : edgeWithWeight[t.first]) {
            // 发现过节点1的环
            if (it.first == 1) {
                // cout << t.first << " " << dist[t.first] << endl;
                if (dist[it.first] == 0) {
                    dist[it.first] = t.second + 1;
                } else {
                    dist[it.first] = min(dist[it.first], t.second + 1);
                }
                // cout << dist[it.first] << endl;
                continue;
            }
            if (dist[t.first] + it.second < dist[it.first]) {
                dist[it.first] = dist[t.first] + it.second;
                q.push({it.first, dist[it.first]});
            }
        }
    }
    cout << (dist[1] == 0 ? -1 : dist[1]) << endl;
}


void ABC_377_D()
{
    int i;
    int n, m;
    int l, r;
    long long ans;

    cin >> n >> m;
    // left[i] - [left[i], i]最大不重叠区间
    vector<int> left(m + 1, 1);
    for (i = 0; i < n; i++) {
        cin >> l >> r;
        left[r] = max(l + 1, left[r]);
    }
    ans = 0;
    for (i = 1; i <= m; i++) {
        left[i] = max(left[i], left[i - 1]);
        ans += i - left[i] + 1;
    }

    cout << ans << endl;
}


void ABC_378_D()
{
    int i, j;
    int ans;
    int H, W, K;

    cin >> H >> W >> K;

    vector<vector<char>> grid(H, vector<char>(W));
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            cin >> grid[i][j];
        }
    }

    // dp[i][j][k] - 移动到(i, j)且刚好走了k步的方法数
    /*vector<vector<vector<long long>>> dp(H, vector<vector<long long>>(W, vector<long long>(K + 1, 0)));
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            dp[i][j][0] = 1;
        }
    }*/

    vector<vector<int>> directions = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    vector<vector<int>> visited(H, vector<int>(W, 0));
    ans = 0;
    function<void (int, int, int)> dfs = [&dfs, &directions, &grid, &visited, &K, &ans](int row, int col, int cnt) {
        visited[row][col] = 1;
        if (cnt == K) {
            ans++;
            visited[row][col] = 0;
            return;
        }
        for (int i = 0; i < 4; i++) {
            auto nr = row + directions[i][0];
            auto nc = col + directions[i][1];
            if (nr < 0 || nr >= grid.size() || nc < 0 || 
                nc >= grid[0].size() || visited[nr][nc] || grid[nr][nc] == '#') {
                continue;
            }
            dfs(nr, nc, cnt + 1);
        }
        visited[row][col] = 0;
    };
    for (i = 0; i < H; i++) {
        for (j = 0; j < W; j++) {
            if (grid[i][j] == '#') {
                continue;
            }
            dfs(i, j, 0);
        }
    }
    cout << ans << endl;
}


void ABC_382_D()
{
    int i;
    int n, m;

    cin >> n >> m;

    int a = m - (n - 1) * 10;
    vector<vector<int>> res;
    vector<int> record;
    function<void (int, int, int)> Generate = [&Generate, &res, &record, &n, &m](int start, int cur, int cnt) {
        if (cnt == n) {
            res.emplace_back(record);
            return;
        }
        int i;
        int diff = (m - start) / (n - 1) + 10;
        for (i = 10; i <= diff; i++) {
            if (cur + i <= m && cur + i + (n - 1 - cnt) * 10 <= m) {
                record.emplace_back(cur + i);
                Generate(start, cur + i, cnt + 1);
                record.pop_back();
            } else {
                break;
            }
        }
    };
    for (i = 1; i <= a; i++) {
        record.emplace_back(i);
        Generate(i, i, 1);
        record.pop_back();
    }
    cout << res.size() << endl;
    for (auto v : res) {
        for (i = 0; i < v.size(); i++) {
            cout << v[i] << (i != v.size() - 1 ? " " : "\n");
        }
    }
}


void ABC_386_D()
{
    int i;
    int n, m;

    cin >> n >> m;

    int x, y;
    char color;
    vector<vector<int>> pos;
    map<int, int> edge;
    for (i = 0; i < m; i++) {
        cin >> x >> y >> color;
        if (color == 'W') {
            if (edge.count(x)) {
                edge[x] = min(edge[x], y);
            } else {
                edge[x] = y;
            }
        } else {
            pos.push_back({x, y});
        }
    }
    if (edge.empty() || pos.empty()) {
        cout << "Yes\n";
        return;
    }

    int cur = edge.begin()->second;
    for (auto it : edge) {
        edge[it.first] = min(edge[it.first], cur);
        cur = edge[it.first];
    }
    for (auto p : pos) {
        auto it = edge.lower_bound(p[0]);
        if (it == edge.end()) {
            it--;
            if (p[1] >= it->second) {
                cout << "No\n";
                return;
            }
        } else {
            if (it == edge.begin()) {
                if (p[0] == it->first && p[1] >= it->second) {
                    cout << "No\n";
                    return;
                }
            } else {
                auto prev = it;
                prev--;
                if ((p[0] == it->first && p[1] >= it->second) || 
                    (p[0] < it->first && p[1] >= prev->second)) {
                    cout << "No\n";
                    return;
                }
            }
        }
    }
    cout << "Yes\n";
}


void ABC_388_D()
{
    int i;
    int n;

    cin >> n;

    vector<int> v(n);
    for (i = 0; i < n; i++) {
        cin >> v[i];
    }

    vector<int> diff(n + 1); // diff[i] = v[i] - v[i - 1]
    for (i = 0; i < n; i++) {
        if (i != 0) {
            diff[i] += diff[i - 1];
            v[i] += diff[i];
        }
        auto t = min(n - 1 - i, v[i]);
        diff[i + 1]++;
        diff[i + 1 + t]--;
        v[i] -= t;
    }

    for (i = 0; i < n; i++) {
        cout << v[i] << (i == n - 1 ? "\n" : " ");
    }
}


void ABC_388_E()
{
    int i, j;
    int n;

    cin >> n;
    vector<int> v(n);
    for (i = 0; i < n; i++) {
        cin >> v[i];
    }

    int left, right, mid;

    left = 0;
    right = n - 1;
    while (left <= right) {
        mid = (right - left) / 2 + left;
        i = 0;
        j = mid + 1;
        while (i <= mid && j < n) {
            if (v[i] * 2 <= v[j]) {
                i++;
                j++;
            } else {
                j++;
            }
        }
        if (i == mid + 1) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    cout << right + 1 << endl;
}


// 正方形四个顶点是否在圆(0.5, 0.5, r)内
bool IsInside(double x, double y, double r)
{
    return (x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5) - r * r < 1e-6;
}
void ABC_389_D()
{
    int i;
    int r;
    int left, right, mid;
    long long a, b;
    long long ans = 0;

    cin >> r;
    if (r == 1) {
        cout << "1" << endl;
        return;
    }
    for (i = -r + 1; i <= r; i++) {
        left = -r;
        right = r;
        while (left <= right) {
            mid = (right - left) / 2 + left;
            if (IsInside(mid, i, r) && IsInside(mid - 1, i, r) &&
                IsInside(mid, i + 1, r) && IsInside(mid - 1, i + 1, r)) {
                right = mid - 1;        
            } else {
                left = mid + 1;
            }
        }
        if (left > r) {
            continue;
        }
        a = left;
        
        left = 0;
        right = r;
        while (left <= right) {
            mid = (right - left) / 2 + left;
            if (IsInside(mid, i, r) && IsInside(mid - 1, i, r) &&
                IsInside(mid, i + 1, r) && IsInside(mid - 1, i + 1, r)) {
                left = mid + 1;
                // printf ("1: %d %d %d\n", i, a, left);
            } else {
                right = mid - 1;
            }
        }
        // printf ("%d %d %d\n", i, a, right);
        b = right;
        ans += b - a + 1;
    }
    cout << ans << endl;
}


void ABC_391_D()
{
    int i;
    int x, y;
    int n, w, q, t, a;

    cin >> n >> w;

    vector<vector<pair<int, int>>> pos(w + 1);
    for (i = 1; i <= n; i++) {
        cin >> x >> y;
        pos[x].push_back({y, i});
    }
    for (i = 1; i <= w; i++) {
        sort(pos[i].begin(), pos[i].end());
    }
    vector<int> finalTime(n + 1, 0x3f3f3f3f); // 每个block最后落下的时间
    int idx = 0;
    int maxTime;
    bool stable = false;
    while (1) {
        stable = false;
        maxTime = 0;
        for (i = 1; i <= w; i++) {
            if (pos[i].size() < idx + 1) { // 保持稳定, 以后都不会消掉
                // printf ("%d\n", i);
                stable = true;
                break;
            }
            maxTime = max(maxTime, pos[i][idx].first);
        }
        if (stable) {
            break;
        }
        for (i = 1; i <= w; i++) {
            finalTime[pos[i][idx].second] = maxTime;
        }
        idx++;
    }
    cin >> q;
    for (i = 0; i < q; i++) {
        cin >> t >> a;
        if (finalTime[a] > t) {
            cout << "Yes\n";
        } else {
            cout << "No\n";
        }
    }
}


struct TriTreeNode {
    int val;
    int no; // 编号
    TriTreeNode *left;
    TriTreeNode *mid;
    TriTreeNode *right;
    TriTreeNode(int val, int no) : val(val), no(no), left(nullptr), mid(nullptr), right(nullptr) {};
    ~TriTreeNode() {
        delete left;
        delete mid;
        delete right;
    }
};
vector<string> trans(string& s)
{
    int i;
    int n;
    int cnt0, cnt1;
    string t;
    vector<string> res;

    res.emplace_back(s);
    while (1) {
        if (s.size() < 3) {
            break;
        }
        t.clear();
        n = s.size();
        for (i = 0; i < n; i += 3) {
            cnt0 = cnt1 = 0;
            if (s[i] == '0') {
                cnt0++;
            } else {
                cnt1++;
            }
            if (s[i + 1] == '0') {
                cnt0++;
            } else {
                cnt1++;
            }
            if (s[i + 2] == '0') {
                cnt0++;
            } else {
                cnt1++;
            }
            if (cnt0 > cnt1) {
                t.append(1, '0');
            } else {
                t.append(1, '1');
            }
        }
        res.emplace_back(t);
        s = t;
    }
    return res;
}
void ABC_391_E()
{
    int j;
    int n, m, layer, no;
    string s;

    cin >> n >> s;

    vector<string> res = trans(s);
    unordered_map<TriTreeNode *, int> nodesNo;
    reverse(res.begin(), res.end());
    n = res.size();
    // 构建3叉树
    TriTreeNode *root = new TriTreeNode(res[0][0] - '0', 0);
    nodesNo[root] = 0;
    queue<TriTreeNode *> q;
    q.push(root);
    layer = 1;
    no = 1;
    while (!q.empty()) {
        if (layer == n) {
            break;
        }
        m = q.size();
        for (j = 0; j < m; j++) {
            auto node = q.front();
            q.pop();
            node->left = new TriTreeNode(res[layer][j * 3] - '0', no);
            q.push(node->left);
            nodesNo[node->left] = no;
            no++;

            node->mid = new TriTreeNode(res[layer][j * 3 + 1] - '0', no);
            q.push(node->mid);
            nodesNo[node->mid] = no;
            no++;

            node->right = new TriTreeNode(res[layer][j * 3 + 2] - '0', no);
            q.push(node->right);
            nodesNo[node->right] = no;
            no++;
        }
        layer++;
    }
    // dp(node, i) - 将node值改变成i的最小操作次数
    vector<vector<int>> dp(no, vector<int>(2, -1));
    function<int (TriTreeNode *, int)> dfs = [&dfs, &dp, &nodesNo](TriTreeNode *node, int val) {
        if (dp[nodesNo[node]][val] != -1) {
            return dp[nodesNo[node]][val];
        }
        if (node->left == nullptr && node->mid == nullptr && node->right == nullptr) {
            if (node->val == val) {
                dp[nodesNo[node]][val] = 0;
            } else {
                dp[nodesNo[node]][val] = 1;
            }
            return dp[nodesNo[node]][val];
        }
        int ans = 0x3f3f3f3f;
        if (val == 0) {
            ans = min({ans, dfs(node->left, 0) + dfs(node->mid, 0) + dfs(node->right, 0),
                            dfs(node->left, 1) + dfs(node->mid, 0) + dfs(node->right, 0),
                            dfs(node->left, 0) + dfs(node->mid, 1) + dfs(node->right, 0),
                            dfs(node->left, 0) + dfs(node->mid, 0) + dfs(node->right, 1)});
        } else {
            ans = min({ans, dfs(node->left, 1) + dfs(node->mid, 1) + dfs(node->right, 1),
                            dfs(node->left, 1) + dfs(node->mid, 1) + dfs(node->right, 0),
                            dfs(node->left, 0) + dfs(node->mid, 1) + dfs(node->right, 1),
                            dfs(node->left, 1) + dfs(node->mid, 0) + dfs(node->right, 1)});
        }
        dp[nodesNo[node]][val] = ans;
        return ans;
    };
    int ans = dfs(root, 1 - root->val);
    cout << ans << endl;
    delete root;
}


void ABC_393_D()
{
    int i;
    int n, idx;
    string s;
    int cnt1, cnt0, mid;

    cin >> n >> s;
    cnt1 = 0;
    for (i = 0; i < n; i++) {
        if (s[i] == '1') {
            cnt1++;
        }
    }
    mid = (cnt1  + 1) / 2;
    cnt1 = 0;
    for (i = 0; i < n; i++) {
        if (s[i] == '1') {
            cnt1++;
            if (cnt1 == mid) {
                idx = i;
                break;
            }
        }
    }
    long long ans = 0;
    cnt0 = 0;
    for (i = idx - 1; i >= 0; i--) {
        if (s[i] == '0') {
            cnt0++;
        } else {
            ans += cnt0;
        }
    }
    cnt0 = 0;
    for (i = idx + 1; i < n; i++) {
        if (s[i] == '0') {
            cnt0++;
        } else {
            ans += cnt0;
        }
    }
    cout << ans << endl;
}


void ABC_393_E()
{
    int i, j;
    int n, k, t;
    int cur;
    unordered_map<int, int> cnt;

    cin >> n >> k;

    vector<int> nums(n);
    for (i = 0; i < n; i++) {
        cin >> nums[i];
        cnt[nums[i]]++;
    }

    int d = *max_element(nums.begin(), nums.end());
    // ans[i] - 包含i的k个最大gcd
    vector<int> ans(d + 1, 1);

    for (i = 1; i <= d; i++) {
        j = 1;
        t = i;
        cur = 0;
        while (1) {
            t = i * j;
            if  (t > d) {
                break;
            }
            if (cnt.count(t)) {
                cur += cnt[t];
            }
            j++;
        }
        // i的倍数一定都有公约数i
        if (cur >= k) {
            t = i;
            j = 1;
            while (1) {
                t = i * j;
                if (t > d) {
                    break;
                }
                ans[t] = i;
                j++;
            }
        }
    }
    for (auto n : nums) {
        cout << ans[n] << endl;
    }
}


void ABC_397_D()
{
    long long i;
    long long n;
    cin >> n;

    // x^3 - y^3 = (x - y)[(x - y)^2 + 3xy] = n; 如果n能分解成 a * b 那么必然 x - y 对应小的那个因子
    // 且 x - y 的范围在[1, n^(1/3)]
    long long diff, multiply;
    for (i = 1; i <= 1e6; i++) {
        if (n % i != 0) {
            continue;
        }
        if (n / i <= i * i || (n / i - i * i) % 3 != 0) {
            continue;
        }
        diff = i;
        multiply = (n / i - i * i) / 3;
        // 由 x - y 和 xy 凑 x + y
        long long sum = sqrt(diff * diff + multiply * 4);
        if (sum * sum == diff * diff + multiply * 4) {
            cout << (sum + diff) / 2 << " " << (sum - diff) / 2 << endl;
            return;
        }
    }
    cout << -1 << endl;
}


void ABC_398_D()
{
    int i;
    int n, r, c;
    int curR, curC;
    string s;

    cin >> n >> r >> c >> s;

    vector<int> prer(n, 0), prec(n, 0);
    set<pair<int, int>> diff;
    string ans;
 
    curR = curC = 0;
    for (i = 0; i < n; i++) {
        if (s[i] == 'N') {
            prer[i] = (i > 0 ? prer[i - 1] - 1 : -1);
            prec[i] = (i > 0 ? prec[i - 1] : 0);
            curR--;
        } else if (s[i] == 'W') {
            prer[i] = (i > 0 ? prer[i - 1] : 0);
            prec[i] = (i > 0 ? prec[i - 1] - 1 : -1);
            curC--;
        }  else if (s[i] == 'S') {
            prer[i] = (i > 0 ? prer[i - 1] + 1 : 1);
            prec[i] = (i > 0 ? prec[i - 1] : 0);
            curR++;
        }  else {
            prer[i] = (i > 0 ? prer[i - 1] : 0);
            prec[i] = (i > 0 ? prec[i - 1] + 1 : 1);
            curC++;
        }
        if (curR == r && curC == c) {
            ans.push_back('1');
        } else if (diff.count({curR - r, curC - c})) {
            ans.push_back('1');
        } else {
            ans.push_back('0');
        }
        // cout << prer[i] << " " << prec[i] << endl;
        diff.insert({prer[i], prec[i]});
    }
    cout << ans << endl;
}


void ABC_400_C()
{
    unsigned long long n;
    unsigned long long left, right, mid;
    long long cnt = 0;
    long long cur = 2;

    cin >> n;

    while (1) {
        left = 1;
        right = 1e9;
        while (left <= right) {
            mid = (right - left) / 2 + left;
            // 注意精度
            if (LLONG_MAX / mid / cur < mid || mid * mid * cur > n) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        cnt += (right + 1) / 2;
        cur <<= 1;
        if (cur > n) {
            break;
        }
    }
    cout << cnt << endl;
}


void ABC_400_D()
{
    // dijkstra
    int i;
    int h, w;
    
    cin >> h >> w;
    
    vector<string> grid(h);
    for (i = 0; i < h; i++) {
        cin >> grid[i];
    }

    int sx, sy, dx, dy;

    cin >> sx >> sy >> dx >> dy;

    int pos;
    int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    vector<vector<int>> cost(h, vector<int>(w, 0x3f3f3f3f));
    // [已使用front kick次数, 位置, 上一次的移动方向, 如果已凿墙的次数]
    priority_queue<tuple<int, int, int, int>, vector<tuple<int, int, int, int>>, greater<>> pq;

    pos = (sx - 1) * w + (sy - 1);
    pq.push({0, pos, -1, 0});
    while (pq.size()) {
        auto [c, pos, dir, cnt] = pq.top();
        pq.pop();
        auto row = pos / w;
        auto col = pos % w;
        if (cost[row][col] < c) {
            continue;
        }
        cost[row][col] = c;
        for (i = 0; i < 4; i++) {
            auto nr = row + directions[i][0];
            auto nc = col + directions[i][1];
            if (nr < 0 || nr >= h || nc < 0 || nc >= w) {
                continue;
            }
            auto npos = nr * w + nc;
            if (grid[nr][nc] == '#') {
                if (cnt == 0) {
                    if (c + 1 < cost[nr][nc]) {
                        cost[nr][nc] = c + 1;
                        pq.push({c + 1, npos, i, 1}); 
                    }
                } else {
                    if (dir == i) { // 同方向上一次已经凿了一面墙
                        if (cost[nr][nc] > c) {
                            cost[nr][nc] = c;
                            pq.push({c, npos, i, 0});
                        }
                    } else {
                        if (c + 1 < cost[nr][nc]) {
                            cost[nr][nc] = c + 1;
                            pq.push({c + 1, npos, i, 1}); 
                        }
                    }
                }
            } else {
                if (cost[nr][nc] > c) {
                    cost[nr][nc] = c;
                    pq.push({c, npos, i, 0});
                }
            }
        }
    }
    cout << cost[dx - 1][dy - 1] << endl;
}


void ABC_403_D()
{
    int i;
    int n, d;
    int maxVal;
    cin >> n >> d;
    vector<int> nums(n);

    map<int, int> data;
    maxVal = 0;
    for (i = 0; i < n; i++) {
        cin >> nums[i];
        data[nums[i]]++;
        maxVal = max(maxVal, nums[i]);
    }
    int ans = 0;
    if (d == 0) {
        for (auto it : data) {
            ans += it.second - 1;   
        }
        cout << ans << endl;
        return;
    }
    // 查并集将相同间隔合并
    UnionFind uf(max(maxVal + 1, n + 1));
    for (auto it : data) {
        if (data.count(it.first + d)) {
            uf.unionSets(it.first, it.first + d);
        }
    }
    unordered_map<int, vector<int>> cnt;
    for (auto it : data) {
        cnt[uf.findSet(it.first)].emplace_back(it.second);
    }

    int m;
    for (auto it : cnt) {
        if (it.second.size() == 1) {
            continue;
        }
        // cout << it.first << ": ";
        // for (auto val : it.second) cout << val << " "; cout << endl;
        // 求最小的移除元素后使剩下元素不相邻的元素和, 相当于求最大不相邻元素和 -- 打家劫舍
        m = it.second.size();
        vector<int> dp(m);
        int sum = 0;
        dp[0] = it.second[0];
        sum += dp[0];
        dp[1] = max(it.second[1], it.second[0]);
        sum += it.second[1];
        for (i = 2; i < m; i++) {
            dp[i] = max(dp[i - 1], dp[i - 2] + it.second[i]);
            sum += it.second[i];
        }
        ans += sum - dp[m - 1];
    }
    cout << ans << endl;
}


void ABC_404_D()
{
    int i, j;
    int n, m, k;
    cin >> n >> m;
    vector<int> fee(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> fee[i];
    }

    int z;
    vector<vector<int>> zoos(n + 1);
    for (i = 0; i < m; i++) {
        cin >> k;
        for (j = 0; j < k; j++) {
            cin >> z;
            zoos[z].emplace_back(i + 1);
        }
    }

    int t;
    int idx;
    long long ans, cost;
    vector<int> bits(n);
    vector<int> cnt;
    ans = LLONG_MAX;

    for (i = 1; i < pow(3, n); i++) {
        t = i;
        idx = 0;
        
        while (idx < n) {
            bits[idx] = t % 3;
            t /= 3;
            idx++;
        }

        cnt.assign(m + 1, 0);
        cost = 0;
        for (j = 0; j < n; j++) {
            if (bits[j]) {
                for (auto it : zoos[j + 1]) {
                    cnt[it] += bits[j];
                }
                cost += fee[j + 1] * bits[j];
            }
        }
        for (j = 1; j <= m; j++) {
            if (cnt[j] < 2) {
                break;
            }
        }
        if (j == m + 1) {
            ans = min(ans, cost);
        }
    }
    cout << ans << endl;
}


void ABC_405_D()
{
    int i, j;
    int h, w;
    int inf = 0x3f3f3f3f;

    cin >> h >> w;

    vector<string> grid(h);
    vector<vector<int>> dist(h, vector<int>(w, inf));
    priority_queue<tuple<int, int, int>, vector<tuple<int, int, int>>, greater<>> q;
    for (i = 0; i < h; i++) {
        cin >> grid[i];
        for (j = 0; j < w; j++) {
            if (grid[i][j] == 'E') {
                q.push({0, i, j});
            }
        }
    }
    int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    char sign[5] = {'<', '^', '>', 'v'};
    while (q.size()) {
        auto [d, r, c] = q.top();
        q.pop();
        if (dist[r][c] < d) {
            continue;
        }
        dist[r][c] = d;
        for (i = 0; i < 4; i++) {
            auto nr = r + directions[i][0];
            auto nc = c + directions[i][1];
            if (nr < 0 || nr >= h || nc < 0 || nc > w || grid[nr][nc] != '.') {
                continue;
            }
            if (d + 1 < dist[nr][nc]) {
                dist[nr][nc] = d + 1;
                grid[nr][nc] = sign[i];
                q.push({d + 1, nr, nc});
            }
        }
    }
    for (i = 0; i < h; i++) {
        cout << grid[i] << endl;
    }
}


void ABC_406_D()
{
    int i;
    int h, w, n;
    int x, y;
    unordered_map<int, unordered_set<int>> row, col;

    cin >> h >> w >> n;

    for (i = 0; i < n; i++) {
        cin >> x >> y;
        row[x].emplace(y);
        col[y].emplace(x);
    }

    int q, type, num;

    cin >> q;
    for (i = 0; i < q; i++) {
        cin >> type >> num;
        if (type == 1) {
            if (row.count(num)) {
                cout << row[num].size() << endl;
                for (auto& it : row[num]) {
                    col[it].erase(num);
                    if (col[it].empty()) {
                        col.erase(it);
                    }
                }
                row.erase(num);
            } else {
                cout << 0 << endl;
            }
        } else {
            if (col.count(num)) {
                cout << col[num].size() << endl;
                for (auto& it : col[num]) {
                    row[it].erase(num);
                    if (row[it].empty()) {
                        row.erase(it);
                    }
                }
                col.erase(num);
            } else {
                cout << 0 << endl;
            }
        }
    }
}


void PlaceDominoes(int r, int c, vector<vector<long long>>& a, vector<vector<int>>& visited, long long xorSum, long long& maxXorSum)
{
    int i, j;
    int h = visited.size();
    int w = visited[0].size();
    int startCol;
    // 横放
    if (c + 1 < w && visited[r][c + 1] == 0) {
        maxXorSum = max(maxXorSum, xorSum ^ a[r][c] ^ a[r][c + 1]);
        visited[r][c] = 1;
        visited[r][c + 1] = 1;
        for (i = r; i < h; i++) {
            if (i == r) {
                startCol = c + 2;
            } else {
                startCol = 0;
            }
            for (j = startCol; j < w; j++) {
                if (visited[i][j] == 0) {
                    PlaceDominoes(i, j, a, visited, xorSum ^ a[r][c] ^ a[r][c + 1], maxXorSum);
                }
            }
        }
        visited[r][c] = 0;
        visited[r][c + 1] = 0;
    }

    // 竖放
    if (r + 1 < h && visited[r + 1][c] == 0) {
        maxXorSum = max(maxXorSum, xorSum ^ a[r][c] ^ a[r + 1][c]);
        visited[r][c] = 1;
        visited[r + 1][c] = 1;
        for (i = r; i < h; i++) {
            if (i == r) {
                startCol = c + 1;
            } else {
                startCol = 0;
            }
            for (j = startCol; j < w; j++) {
                if (visited[i][j] == 0) {
                    PlaceDominoes(i, j, a, visited, xorSum ^ a[r][c] ^ a[r + 1][c], maxXorSum);
                }
            }
        }
        visited[r][c] = 0;
        visited[r + 1][c] = 0;
    }
}
void ABC_407_D()
{
    int i, j;
    int h, w;
    long long x, ans;

    cin >> h >> w;

    vector<vector<long long>> a(h, vector<long long>(w));
    vector<vector<int>> visited(h, vector<int>(w, 0));

    x = 0;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            cin >> a[i][j];
            x ^= a[i][j];
        }
    }

    ans = x;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            PlaceDominoes(i, j, a, visited, x, ans);
        }
    }
    cout << ans << endl;
}


// 类似于leetcode "秋叶收藏集"
void ABC_408_D()
{
    int i;
    int n;
    string s;
    cin >> n >> s;

    if (n <= 2) {
        cout << 0 << endl;
        return;
    }

    // 组成形式 000111000 其中每一段的字符个数都可以为0
    vector<vector<int>> dp(n, vector<int>(3, 0x3f3f3f3f));

    int ans = n;
    if (s[0] == '0') {
        dp[0][0] = 0;
        dp[0][1] = 1;
        dp[0][2] = 0;
    } else {
        dp[0][0] = 1;
        dp[0][1] = 0;
        dp[0][2] = 1;
    }
    for (i = 1; i < n; i++) {
        if (s[i] == '0') {
            dp[i][0] = dp[i - 1][0];
            dp[i][1] = min(dp[i - 1][0], dp[i - 1][1]) + 1;
            dp[i][2] = min(dp[i - 1][1], dp[i - 1][2]);
        } else {
            dp[i][0] = dp[i - 1][0] + 1;
            dp[i][1] = min(dp[i - 1][0], dp[i - 1][1]);
            dp[i][2] = min(dp[i - 1][1], dp[i - 1][2]) + 1;
        }
    }
    ans = min({dp[n - 1][0], dp[n - 1][1], dp[n - 1][2]});
    // cout << "ans = " << ans << endl;
    cout << ans << endl;
}


void ABC_410_D()
{
    int i;
    int n, m;

    cin >> n >> m;

    int from, to, weight;
    vector<vector<pair<int, int>>> edges(n + 1);
    for (i = 0; i < m; i++) {
        cin >> from >> to >> weight;
        edges[from].push_back({to, weight});
    }

    // weight < 1024
    // visited[i][j] - 到i点是否有xor值为j的情况
    vector<vector<bool>> visited(n + 1, vector<bool>(1024, false));
    queue<pair<int, int>> q;

    visited[1][0] = true;
    q.push({1, 0});
    while (!q.empty()) {
        auto [cur, xorVal] = q.front();
        q.pop();

        for (auto& [next, weight] : edges[cur]) {
            auto n_xorVal = (xorVal ^ weight);
            if (visited[next][n_xorVal] == false) {
                visited[next][n_xorVal] = true;
                q.push({next, n_xorVal});
            }
        }
    }
    for (i = 0; i < 1024; i++) {
        if (visited[n][i]) {
            cout << i << endl;
            return;
        }
    }
    cout << -1 << endl;
}


void ABC_410_E()
{
    int i, j;
    int n, h, m;
    int inf = 0x3f3f3f3f;

    cin >> n >> h >> m;

    vector<int> a(n), b(n);
    for (i = 0; i < n; i++) {
        cin >> a[i] >> b[i];
    }

    // dp[i][j] - 击败第i个怪物消耗j生命值的最小魔法使用量(m)
    vector<vector<int>> dp(n, vector<int>(h + 1, inf));

    if (a[0] <= h) {
        dp[0][a[0]] = 0;
    }
    if (b[0] <= m) {
        dp[0][0] = b[0];
    }
    for (i = 1; i < n; i++) {
        for (j = 0; j <= h; j++) {
            if (dp[i - 1][j] != inf) {
                if (j + a[i] <= h) {
                    dp[i][j + a[i]] = min(dp[i][j + a[i]], dp[i - 1][j]);
                }
                if (dp[i - 1][j] + b[i] <= m) {
                    dp[i][j] = min(dp[i][j], dp[i - 1][j] + b[i]);
                }
            }
        }
    }
    int ans = 0;
    for (i = 0; i < n; i++) {
        for (j = 0; j <= h; j++) {
            if (dp[i][j] != inf) {
                ans = i + 1;
                break;
            }
        }
    }
    cout << ans << endl;
}


void ABC_414_D()
{
    // 问题转化为: 一个长度为n的单调不减数组, 分成m个连续子数组, 求每个子数组首尾之差(正数)之和的最小值
    // 再转化一下, 实际可计算最后一个元素与第一个元素之差, 再减去m - 1个最大相邻元素之和
    int i;
    int m, n;
    long long ans;

    cin >> n >> m;

    vector<long long> x(n);
    for (i = 0; i < n; i++) {
        cin >> x[i];
    }
    sort(x.begin(), x.end());
    vector<long long> diff;
    for (i = 1; i < n; i++) {
        diff.emplace_back(x[i] - x[i - 1]);
    }
    sort(diff.rbegin(), diff.rend());
    long long a = 0;
    for (i = 0; i < m - 1; i++) {
        a += diff[i];
    }
    ans = x[n - 1] - x[0] - a;
    cout << ans << endl;
}


void ABC_419_D()
{
    int i;
    int n, m;
    int l, r;
    string s, t;

    cin >> n >> m >> s >> t;

    vector<int> diff(n + 1, 1); // diff[i] = a[i] / a[i - 1];
    vector<int> a(n, 1);
    for (i = 0; i < m; i++) {
        cin >> l >> r;
        diff[l - 1] *= -1;
        diff[r] *= -1;
    }
    string ans(n, ' ');
    for (i = 0; i < n; i++) {
        if (i == 0) {
            a[i] = diff[0];
        } else {
            a[i] = diff[i] * a[i - 1];
        }
        if (a[i] == -1) {
            ans[i] = t[i];
        } else {
            ans[i] = s[i];
        }
    }
    cout << ans << endl;
}


void ABC_420_D()
{
    int i, j;
    int h, w;
    int s, g;

    cin >> h >> w;
    vector<string> grid(h);
    for (i = 0; i < h; i++) {
        cin >> grid[i];
        for (j = 0; j < w; j++) {
            if (grid[i][j] == 'S') {
                s = i * w + j;
            } else if (grid[i][j] == 'G') {
                g = i * w + j;
            }
        }
    }

    int directions[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    vector<vector<int>> dist(h * w, vector<int>(2, INT_MAX));
    priority_queue<tuple<int, int, int>, vector<tuple<int, int, int>>, greater<>> pq;
    pq.push({0, s, 0});
    while (!pq.empty()) {
        auto [d, pos, state] = pq.top();
        pq.pop();
        if (dist[pos][state] < d) {
            continue;
        }
        dist[pos][state] = d;
        for (i = 0; i < 4; i++) {
            auto nr = pos / w + directions[i][0];
            auto nc = pos % w + directions[i][1];
            if (nr < 0 || nr >= h || nc < 0 || nc >= w || grid[nr][nc] == '#') {
                continue;
            }
            auto npos = nr * w + nc;
            if (grid[nr][nc] == 'o' && state == 0 && dist[npos][state] > d + 1) {
                dist[npos][state] = d + 1;
                pq.push({d + 1, npos, state});
            }
            if (grid[nr][nc] == 'x' && state == 1 && dist[npos][state] > d + 1) {
                dist[npos][state] = d + 1;
                pq.push({d + 1, npos, state});
            }
            if (grid[nr][nc] == '?' && dist[npos][1 - state] > d + 1) {
                dist[npos][1 - state] = d + 1;
                pq.push({d + 1, npos, 1 - state});
            }
            if ((grid[nr][nc] == '.' || grid[nr][nc] == 'G' || grid[nr][nc] == 'S') && dist[npos][state] > d + 1) {
                dist[npos][state] = d + 1;
                pq.push({d + 1, npos, state});
            }
        }
    }
    int ans = min(dist[g][0], dist[g][1]);
    if (ans == INT_MAX) {
        cout << -1 << endl;
    } else {
        cout << ans << endl;
    }
}


void ABC_422_D()
{
    int i;
    int n, k, m;
    int x;

    cin >> n >> k;

    int len = 1 << n;
    vector<int> ans(len);
    auto dfs = [&](auto&& self, int cur, int n, int idx) {
        if (n == 0) {
            ans[idx] = cur;
            return;
        }
        self(self, cur / 2, n - 1, idx * 2);
        self(self, cur - cur / 2, n - 1, idx * 2 + 1);
    };

    dfs(dfs, k, n, 0);

    vector<int> nextlvl = ans;
    vector<int> t;
    x = 0;
    while (nextlvl.size() > 1) {
        x = max(x, *max_element(nextlvl.begin(), nextlvl.end()) - *min_element(nextlvl.begin(), nextlvl.end()));
        m = nextlvl.size();
        t.clear();
        for (i = 1; i < m; i += 2) {
            t.emplace_back(nextlvl[i] + nextlvl[i - 1]);
        }
        nextlvl = t;
    }
    cout << x << endl;
    for (auto a : ans) cout << a << " "; cout << endl;
}


void ABC_426_C()
{
    int i, j;
    int n;
    int q, x, y;
    int ans;
    int curMinVer = 1;

    cin >> n >> q;
    vector<int> os(n + 1, 1);
    for (i = 0; i < q; i++) {
        cin >> x >> y;
        if (x < curMinVer) {
            cout << 0 << endl;
            continue;
        }
        ans = 0;
        j = curMinVer;
        while (j <= x) {
            os[y] += os[j];
            ans += os[j];
            j++;
        }
        curMinVer = x + 1;
        cout << ans << endl;
    }
}


void ABC_426_D()
{
    int i;
    int n;
    int maxLen0, maxLen1, cnt;
    int cnt0, cnt1;
    string s;

    cin >> n >> s;

    maxLen0 = maxLen1 = 0;
    cnt0 = cnt1 = 0;
    cnt = 1;
    for (i = 0; i < n; i++) {
        if (s[i] == '0') {
            cnt0++;
        } else {
            cnt1++;
        }
        if (i > 0) {
            if (s[i] == s[i - 1]) {
                cnt++;
            } else {
                if (s[i] == '0') {
                    maxLen1 = max(maxLen1, cnt);
                } else {
                    maxLen0 = max(maxLen0, cnt);
                }
                cnt = 1;
            }
        }
    }
    if (s[n - 1] == '0') {
        maxLen0 = max(maxLen0, cnt);
    } else {
        maxLen1 = max(maxLen1, cnt);
    }

    int keep0, keep1;

    // 全变成0, 0的转变cost为2, 1为1, 反之亦然
    keep0 = cnt1 + cnt0 * 2 - maxLen0 * 2;
    keep1 = cnt1 * 2 + cnt0 - maxLen1 * 2;
    cout << min(keep0, keep1) << endl;
}


void ABC_427_D()
{
    int i, j;
    int n, m, k;
    int a, b;
    string s;
    cin >> n >> m >> k >> s;

    vector<vector<int>> edges(n + 1);

    for (i = 0; i < m; i++) {
        cin >> a >> b;
        edges[a].emplace_back(b);
    }

    int alice = 1;
    int bob = 2;
    // dp[i][j] - 经过j次操作, 落在i处, 接下来谁会赢 - alice 1  bob 2
    vector<vector<int>> dp(n + 1, vector<int>(k * 2 + 1));

    for (i = 0; i < n; i++) {
        dp[i + 1][k * 2] = (s[i] == 'A' ? alice : bob);
    }
    int cntA, cntB;
    for (j = k * 2 - 1; j >= 0; j--) {
        for (i = 1; i <= n; i++) {
            cntA = cntB = 0;
            for (auto& next : edges[i]) {
                if (dp[next][j + 1] == alice) {
                    cntA++;
                } else {
                    cntB++;
                }
            }
            if (j % 2 == 1) { // bob
                if (cntB > 0) {
                    dp[i][j] = bob;
                } else {
                    dp[i][j] = alice;
                }
            } else { // alice
                if (cntA > 0) {
                    dp[i][j] = alice;
                } else {
                    dp[i][j] = bob;
                }
            }
        }
    }
    // cout << dp[1][0] << endl;
    cout << (dp[1][0] == alice ? "Alice" : "Bob") << endl;
}


void ABC_428_D()
{
    int i;
    int l, r;
    long long c, d;

    cin >> c >> d;

    long long low, high;
    long long maxX, minX;
    long long ans, base;

    l = to_string(c + 1).size();
    r = to_string(c + d).size();
    base = pow(10, l - 1);
    ans = 0;
    for (i = l; i <= r; i++) {
        minX = max(base - c, 1ll);
        maxX = min(base * 10 - c - 1, d);
        if (to_string(minX + c).size() == to_string(maxX + c).size()) {
            low = (base * 10 + 1) * c + minX;
            high = (base * 10 + 1) * c + maxX;
            if (high >= low) {
                ans += floor(sqrtl(high)) - ceil(sqrtl(low)) + 1;
            }
        }
        base *= 10;
    }
    cout << ans << endl;
}


void ABC_429_E()
{
    int i;
    int n, m;
    int a, b;
    cin >> n >> m;
    vector<vector<int>> edges(n + 1);
    for (i = 0; i < m; i++) {
        cin >> a >> b;
        edges[a].emplace_back(b);
        edges[b].emplace_back(a);
    }

    struct node {
        int from;
        int cur;
        int d;
    };

    string s;
    cin >> s;
    queue<node> q;
    vector<int> dist(n + 1);
    for (i = 0; i < n; i++) {
        if (s[i] == 'S') {
            q.push(node(i + 1, i + 1, 0));
        }
    }

    // 访问次数
    vector<int> visited(n + 1, 0);
    // src[i] - 当前到i的原始点
    vector<int> src(n + 1);
    while (!q.empty()) {
        auto [from, cur, d] = q.front();
        q.pop();
        for (auto& next : edges[cur]) {
            if (visited[next] < 2 && src[next] != from) {
                dist[next] += d + 1;
                visited[next]++;
                src[next] = from;
                q.push({from, next, d + 1});
            }
        }
    }
    for (i = 0; i < n; i++) {
        if (s[i] == 'D') {
            cout << dist[i + 1] << endl;
        }
    }
}


void ABC_431_D()
{
    int i, j;
    int n;

    cin >> n;

    vector<long long> w(n), h(n), b(n);

    int tolWeight = 0;
    for (i = 0; i < n; i++) {
        cin >> w[i] >> h[i] >> b[i];
        tolWeight += w[i];
    }
    // dp[i][w] - 前i个物品, 头部重量为w时, 可以得到的最大"幸福值"
    // 头部最大weight = tolWeight / 2
    int maxW = tolWeight / 2;
    vector<vector<long long>> dp(n + 1, vector<long long>(maxW + 1, -1));

    dp[0][0] = 0;
    for (i = 1; i <= n; i++) {
        for (j = 0; j <= maxW; j++) {
            // body 直接加到body上
            if (dp[i - 1][j] != -1) {
                dp[i][j] = max(dp[i][j], dp[i - 1][j] + b[i - 1]);
            }
            // head
            if (j - w[i - 1] >= 0 && dp[i - 1][j - w[i - 1]] != -1) {
                dp[i][j] = max(dp[i][j], dp[i - 1][j - w[i - 1]] + h[i - 1]);
            }
        }
    }

    long long ans;
    ans = *max_element(dp[n].begin(), dp[n].end());
    cout << ans << endl;
}


void ABC_432_C()
{
    int i;
    long long n, x, y, w;
    long long ans;

    cin >> n >> x >> y;

    vector<long long> a(n);
    long long sum = 0;
    for (i = 0; i < n; i++) {
        cin >> a[i];
        sum += a[i];
    }
    // si + li = ai;
    // si * x + li * y = w;
    // li = (w - ai * x) / (y - x) 且要被整除
    // 所以每个ai * x 都要mod (y - x) 同余
    long long d = y - x;
    long long r = a[0] * x % d;
    for (i = 0; i < n; i++) {
        if (a[i] * x % d != r) {
            cout << -1 << endl;
            return;
        }
    }
    // li 要尽可能大, max(li) = (w - min(ai) * x) / (y - x)
    // 且此时si = 0
    sort(a.begin(), a.end());

    w = a[0] * y;
    ans = 0;
    for (i = 0; i < n; i++) {
        if (a[i] * x > w) {
            cout << -1 << endl;
            return;
        }
        ans += (w - a[i] * x) / d;
    }
    cout << ans << endl;
}


void ABC_434_D()
{
    int i, j;
    int n;
    cin >> n;
    vector<long long> u(n), d(n), l(n), r(n);
    
    vector<vector<long long>> diff(2002, vector<long long>(2002, 0));
    vector<vector<long long>> grid(2002, vector<long long>(2002, 0));
    // 二维差分
    for (i = 0; i < n; i++) {
        cin >> u[i] >> d[i] >> l[i] >> r[i];
        diff[u[i]][l[i]]++;
        diff[u[i]][r[i] + 1]--;
        diff[d[i] + 1][l[i]]--;
        diff[d[i] + 1][r[i] + 1]++;
    }

    int cnt = 0;
    vector<vector<int>> onlyone(2001, vector<int>(2001, 0));
    for (i = 1; i <= 2000; i++) {
        for (j = 1; j <= 2000; j++) {
            grid[i][j] = diff[i][j] + grid[i][j - 1] + grid[i - 1][j] - grid[i - 1][j - 1];
            if (grid[i][j] > 0) {
                cnt++;
                if (grid[i][j] == 1) {
                    onlyone[i][j] = 1;
                }
            }
        }
    }

    // 初始未覆盖
    int init = 2000 * 2000 - cnt;
    // 只有1朵云覆盖区域统计
    vector<vector<int>> prefix_onlyone(2001, vector<int>(2001, 0));
    for (i = 1; i <= 2000; i++) {
        for (j = 1; j <= 2000; j++) {
            prefix_onlyone[i][j] = prefix_onlyone[i][j - 1] + prefix_onlyone[i - 1][j] - prefix_onlyone[i - 1][j - 1]
                + onlyone[i][j];
        }
    }
    for (i = 0; i < n; i++) {
        cnt = prefix_onlyone[d[i]][r[i]] - prefix_onlyone[u[i] - 1][r[i]] 
                - prefix_onlyone[d[i]][l[i] - 1] 
                + prefix_onlyone[u[i] - 1][l[i] - 1];

        cout << init + cnt << endl;
    }
}


void ABC_437_C()
{
    int i;
    int n;
    cin >> n;
    vector<int> w(n), p(n);
    vector<pair<long long, long long>> vp;
    for (i = 0; i < n; i++) {
        cin >> w[i] >> p[i];
        vp.push_back({w[i], p[i]});
    }
    // 将一头鹿从板子上变为拉板子的状态, 相当于板子上减少了w[i], 同时又增加了p[i]的作用力, 故按w[i] + p[i]降序排列
    sort(vp.begin(), vp.end(), [](const pair<long long, long long>& a, const pair<long long, long long>& b) {
        return a.first + a.second > b.first + b.second;
    });
    /* for (auto v : vp) {
        cout << v.first << " " << v.second << endl;
    } */
    vector<vector<long long>> prefix(n, vector<long long>(2));
    prefix[0][0] = vp[0].first;
    prefix[0][1] = vp[0].second;

    for (i = 1; i < n; i++) {
        prefix[i][0] = prefix[i - 1][0] + vp[i].first;
        prefix[i][1] = prefix[i - 1][1] + vp[i].second;
    }
    int ans = 0;
    for (i = 0; i < n; i++) {
        if (prefix[i][1] >= prefix[n - 1][0] - prefix[i][0]) {
            ans = n - 1 - i;
            break;
        }
    }
    cout << ans << endl;
}


void ABC_439_E()
{
    int i;
    int n;
    int a, b;
    int ans;
    vector<pair<int, int>> vp;

    cin >> n;
    for (i = 0; i < n; i++) {
        cin >> a >> b;
        vp.push_back({a, b});
    }

    sort(vp.begin(), vp.end(), [](const pair<int, int>& a, const pair<int, int>& b) {
        // 处理同一个放风筝点
        if (a.first == b.first) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });

    // 求vp[i].second的最长递增子序列

    vector<int> lower;
    vector<int> dp(n);
    int left, right, mid;
    lower.emplace_back(vp[0].second);
    ans = 1;
    dp[0] = 1;
    for (i = 1; i < n; i++) {
        left = 0;
        right = lower.size() - 1;
        while (left <= right) {
            mid = (right - left) / 2 + left;
            if (lower[mid] < vp[i].second) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        if (left == lower.size()) {
            if (vp[i].second == lower[right]) {
                dp[i] = lower.size();
            } else {
                lower.emplace_back(vp[i].second);
                dp[i] = lower.size();
            }
        } else {
            lower[left] = vp[i].second;
            dp[i] = left + 1;
        }
        ans = max(ans, dp[i]);
    }
    // for (auto lo : lower) cout << lo << " "; cout << endl;
    cout << ans << endl;
}


void ABC_440_D()
{
    int i;
    int n, q;

    cin >> n >> q;

    vector<int> a(n);
    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    sort(a.begin(), a.end());

    int x, y;
    int cnt1, cnt2;
    bool f;
    long long left, right, mid;
    for (i = 0; i < q; i++) {
        cin >> x >> y;
        left = x;
        right = 2e9;
        f = false;
        while (left <= right) {
            mid = (right - left) / 2 + left;
            auto it = lower_bound(a.begin(), a.end(), x);
            if (it == a.end()) {
                cout << x + y - 1 << endl;
                f = true;
                break;
            }
            auto it1 = lower_bound(a.begin(), a.end(), mid);
            if (it1 == a.end() || *it1 > mid) {
                it1--;
            }
            cnt1 = mid - x + 1;
            cnt2 = it1 - it + 1;
            if (cnt1 - cnt2 >= y) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        if (f == false) {
            cout << left << endl;
        }
    }
}


void ABC_446_E()
{
    int i, j;
    int m, a, b;
    cin >> m >> a >> b;

    const int size = 1000;
    vector<pair<int, int>> e[size + 1][size + 1];
    vector<vector<int>> visited(size + 1, vector<int>(size + 1, 0));

    auto dfs = [&](auto&& self, int u, int v) -> void {
        if (visited[u][v]) {
            return;
        }
        visited[u][v] = 1;
        for (auto p : e[u][v]) {
            self(self, p.first, p.second);
        }
    };

    // 建图(前驱节点)
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            e[j][(j * a + i * b) % m].push_back({i, j});
        }
    }
    // 所有不符合的(x, y)对
    for (i = 0; i < m; i++) {
        dfs(dfs, 0, i);
        dfs(dfs, i, 0);
    }
    int ans = 0;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            if (visited[i][j] == 0) {
                ans++;
            }
        }
    }
    cout << ans << "\n";
}


void ABC_447_E()
{
    int i;
    int n, m, u, v;
    int mod = 998244353;
    cin >> n >> m;
    vector<pair<int, int>> edges;
    for (i = 0; i < m; i++) {
        cin >> u >> v;
        edges.push_back({u, v});
    }

    UnionFind uf(n + 1);
    int cur = n;
    long long ans = 0;
    for (i = m - 1; i >= 0; i--) {
        auto [u, v] = edges[i];
        // 两个不同rank连通, 连通分量减一
        if (uf.findSet(u) != uf.findSet(v)) {
            if (cur - 1 >= 2) {
                uf.unionSets(u, v);
                cur--;
            } else {
                ans = (ans + FastPow(2, i + 1)) % mod;
            }
        }
    }
    cout << ans << "\n";
}


void ABC_488_D()
{
    int i;
    int n;
    cin >> n;
    vector<int> a(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> a[i];
    }

    int u, v;
    vector<vector<int>> edges(n + 1);
    vector<int> visited(n + 1, 0);
    for (i = 0; i < n - 1; i++) {
        cin >> u >> v;
        edges[u].emplace_back(v);
        edges[v].emplace_back(u);
    }

    map<int, int> cnt;
    // cnt[a[node]] 频次
    map<int, set<int>, greater<>> freq;
    vector<string> ans(n + 1);
    auto dfs = [&](auto&& self, int node) -> void {
        cnt[a[node]]++;
        if (cnt[a[node]] == 1) {
            freq[1].emplace(a[node]);
        } else {
            if (freq[cnt[a[node]] - 1].size() == 1) {
                freq.erase(cnt[a[node]] - 1);
            } else {
                freq[cnt[a[node]] - 1].erase(a[node]);
            }
            freq[cnt[a[node]]].emplace(a[node]);
        }
        if (freq.begin()->first >= 2) {
            ans[node] = "Yes";
        } else {
            ans[node] = "No";
        }
        visited[node] = 1;
        for (auto next : edges[node]) {
            if (visited[next] == 0) {
                self(self, next);
            }
        }
        // 还原
        if (cnt[a[node]] == 1) {
            if (freq[1].size() == 1) {
                freq.erase(1);
            } else {
                freq[1].erase(node);
            }
            cnt.erase(a[node]);
        } else {
            if (freq[cnt[a[node]]].size() == 1) {
                freq.erase(cnt[a[node]]);
            } else {
                freq[cnt[a[node]]].erase(a[node]);
            }
            freq[cnt[a[node]] - 1].emplace(a[node]);
            cnt[a[node]]--;
        }
    };
    dfs(dfs, 1);
    for (i = 1; i <= n; i++) {
        cout << ans[i] << "\n";
    }
}


void ABC_489_D()
{
    int l, r, d, u;
    int i;
    cin >> l >> r >> d >> u;
    long long ans = 0;
    int a, b;
    for (i = d; i <= u; i++) {
        a = -abs(i);
        b = -a;
        // 想象为[a, b] 和 [l, r] 两个区间进行重叠的情况来讨论
        // 注意三目运算符的优先级低于四则运算
        if (b % 2 == 1) { // odd
            if (l >= b) {
                ans += (r - l + 1) / 2 + ((l % 2 == 0 && r % 2 == 0) ? 1 : 0);
            } else if (l >= a) {
                if (r >= b) {
                    ans += (r - b + 1) / 2;
                } else {
                    // 没有满足条件的点
                }
            } else {
                if (r >= b) {
                    ans += (r - b + 1) / 2;
                    ans += (a - l + 1) / 2;
                } else if (r >= a) {
                    ans += (a - l + 1) / 2;
                } else {
                    ans += (r - l + 1) / 2 + ((l % 2 == 0 && r % 2 == 0) ? 1 : 0);
                }
            }
        } else { // even
            if (l >= b) {
                ans += (r - l + 1) / 2 + ((l % 2 == 0 && r % 2 == 0) ? 1 : 0);
            } else if (l >= a) {
                if (r >= b) {
                    ans += b - l + 1;
                    ans += (r - b) / 2;
                } else {
                    ans += r - l + 1;
                }
            } else {
                if (r >= b) {
                    ans += (r - b) / 2;
                    ans += (a - l) / 2;
                    ans += b - a + 1;
                } else if (r >= a) {
                    ans += r - a + 1;
                    ans += (a - l) / 2;
                } else {
                    ans += (r - l + 1) / 2 + ((l % 2 == 0 && r % 2 == 0) ? 1 : 0);
                }
            }
        }
        // printf ("ans = %d\n", ans);
    }
    cout << ans << "\n";
}


void ABC_453_D()
{
    int i, j;
    int h, w;
    int S, G;
    int base = 1000000;

    vector<vector<int>> directions = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}}; // URDL
    string dir = "URDL";
    cin >> h >> w;
    vector<string> s(h);

    // 二维转一维
    S = G = -1;
    for (i = 0; i < h; i++) {
        cin >> s[i];
        for (j = 0; j < w; j++) {
            if (s[i][j] == 'S') {
                S = i * w + j;
            }
            if (s[i][j] == 'G') {
                G = i * w + j;
            }
        }
    }

    string route;
    vector<vector<bool>> visited(h * w, vector<bool>(4, false));
    queue<pair<int, int>> q;
    // map<pair<int, int>, pair<int, int>> prev; 效率太低
    unordered_map<int, int> prev; // 上一个位置 = pos + (d + 1) * base
    q.push({S, 0});
    while (!q.empty()) {
        auto [pos, d] = q.front();
        q.pop();
        if (pos == G) {
            cout << "Yes\n";
            while (pos != S) {
                route += dir[d];
                auto cur = pos + (d + 1) * base;
                pos = prev[cur] % base;
                d = (prev[cur] - pos) / base - 1;
                // cout << pos << " " << d << endl;
            }
            reverse(route.begin(), route.end());
            cout << route << "\n";
            return;
        }
        auto x = pos / w;
        auto y = pos % w;
        if (s[x][y] == 'o') {
            auto nx = x + directions[d][0];
            auto ny = y + directions[d][1];
            auto npos = nx * w + ny;
            if (nx < 0 || nx >= h || ny < 0 || ny >= w || s[nx][ny] == '#' || visited[npos][d]) {
                continue;
            }
            visited[npos][d] = true;
            prev[npos + (d + 1) * base] = pos + (d + 1) * base;
            q.push({npos, d});
        } else if (s[x][y] == 'x') {
            for (i = 0; i < 4; i++) {
                if (d == i) {
                    continue;
                }
                auto nx = x + directions[i][0];
                auto ny = y + directions[i][1];
                auto npos = nx * w + ny;
                if (nx < 0 || nx >= h || ny < 0 || ny >= w || s[nx][ny] == '#' || visited[npos][i]) {
                    continue;
                }
                visited[npos][i] = true;
                prev[npos + (i + 1) * base] = pos + (d + 1) * base;
                q.push({npos, i});
            }
        } else {
            for (i = 0; i < 4; i++) {
                auto nx = x + directions[i][0];
                auto ny = y + directions[i][1];
                auto npos = nx * w + ny;
                if (nx < 0 || nx >= h || ny < 0 || ny >= w || s[nx][ny] == '#' || visited[npos][i]) {
                    continue;
                }
                visited[npos][i] = true;
                prev[npos + (i + 1) * base] = pos + (d + 1) * base;
                q.push({npos, i});
            }
        }
    }
    cout << "No\n";
}


void ABC_458_E()
{
    int i;
    int mod = 998244353;
    int x1, x2, x3;
    int n = 2e6;

    cin >> x1 >> x2 >> x3;

    // 1和3不能相邻, 需要用2隔开, x2个"2"的隔板可以产生x2 + 1个间隙
    // 来分别放置1和3, 相当于x2 + 1个盒子
    // 从x2 + 1 选k个盒子放置x1个1, 每个盒子不为空
    // 同时从剩下的 x2 + 1 - k个盒子放置x3个3, 此处允许出现空的盒子

    // 预处理
    vector<long long> fact(n + 1);
    fact[0] = 1;
    for (i = 1; i <= n; i++) {
        fact[i] = fact[i - 1] * i % mod;
    }

    vector<long long> inv(n + 1); // 阶乘逆元
    inv[n] = FastPow(fact[n], mod - 2, mod); // 费马小定理
    for (i = n - 1; i >= 0; i--) {
        inv[i] = inv[i + 1] * (i + 1) % mod;
    }

    int box = min(x2 + 1, x1); // x1 保证能放到每一个盒子 最多盒子数量
    long long w1, w2, w3;
    long long ans = 0;
    for (i = 1; i <= box; i++) {
        w1 = fact[x2 + 1] * inv[i] % mod * inv[x2 + 1 - i] % mod; // i个盒子的选择
        w2 = fact[x1 - 1] * inv[i - 1] % mod * inv[x1 - i] % mod; // x1放i个盒子, 隔板法
        if (x2 - i < 0) {
            w3 = 0;
        } else {
            w3 = fact[x2 - i + x3] * inv[x2 - i] % mod * inv[x3] % mod; // 剩下的盒子放x3, 借球 + 隔板法
        }
        ans = (ans + w1 * w2 % mod * w3) % mod;
    }

    cout << ans << "\n";
}


void ABC_459_E()
{
    int i;
    int n;
    int mod = 998244353;

    cin >> n;
    vector<vector<int>> edges(n + 1);
    vector<int> p(n + 1);
    vector<long long> c(n + 1), d(n + 1);
    for (i = 2; i <= n; i++) {
        cin >> p[i];
        edges[p[i]].emplace_back(i);
    }
    for (i = 1; i <= n; i++) {
        cin >> c[i];
    }
    for (i = 1; i <= n; i++) {
        cin >> d[i];
    }
    vector<long long> candies(n + 1), need(n + 1);
    // 后缀糖果数
    auto dfs1 = [&](auto&& self, int cur) -> long long {
        if (edges[cur].empty()) {
            candies[cur] = c[cur];
            return c[cur];
        }
        long long ans = c[cur];
        for (auto next : edges[cur]) {
            ans += self(self, next);
        }
        candies[cur] = ans;
        return ans;
    };
    // 后缀需求数
    auto dfs2 = [&](auto&& self, int cur) -> long long {
        if (edges[cur].empty()) {
            need[cur] = d[cur];
            return d[cur];
        }
        long long ans = d[cur];
        for (auto next : edges[cur]) {
            ans += self(self, next);
        }
        need[cur] = ans;
        return ans;
    };
    dfs1(dfs1, 1);
    dfs2(dfs2, 1);

    for (i = 1; i <= n; i++) {
        if (candies[i] < need[i]) {
            cout << 0 << "\n";
            return;
        }
    }

    vector<long long> dp(n + 1);
    // 后缀组合数学
    auto dfs3 = [&](auto&& self, int cur) -> long long {
        if (edges[cur].empty()) {
            dp[cur] = Combine(candies[cur], need[cur], mod);
            return dp[cur];
        }
        long long ans = Combine(candies[cur] - (need[cur] - d[cur]), d[cur], mod);
        for (auto next : edges[cur]) {
            ans = ans * self(self, next) % mod;
        }
        dp[cur] = ans;
        return ans;
    };
    dfs3(dfs3, 1);
    // for (i = 1; i <= n; i++) cout << dp[i] << " ";
    cout << dp[1] << "\n";
}


void ABC_461_D()
{
    int i, p, q;
    int h, w, k;

    cin >> h >> w >> k;

    int one = 0;
    int n = h * w;
    vector<int> pre;
    vector<string> grid(h);
    vector<vector<int>> g(h, vector<int>(w));
    for (i = 0; i < h; i++) {
        cin >> grid[i];
        for (q = 0; q < w; q++) {
            g[i][q] = grid[i][q] - '0';
            if (grid[i][q] == '1') {
                one++;
            }
        }
    }
    if (one < k) {
        cout << 0 << "\n";
        return;
    }

    auto Cnt = [](vector<int>& nums, int k, vector<int>& pre, int n) -> long long {
        // unordered_map<int, int> pre; 哈希表被卡
        pre.assign(n, 0);
        int i;
        int len = nums.size();
        int sum = 0;
        long long ans = 0;
        for (i = 0; i < len; i++) {
            sum += nums[i];
            if (sum == k) {
                ans++;
            }
            if (sum - k >= 0) {
                ans += pre[sum - k];
            }
            pre[sum]++;
        }
        return ans;
    };

    vector<int> colSum(w, 0);
    long long ans = 0;
    for (i = 0; i < h; i++) {
        colSum.assign(w, 0);
        for (p = i; p < h; p++) {
            for (q = 0; q < w; q++) {
                colSum[q] += g[p][q];
            }
            // for (auto v : colSum) cout << v << " "; cout << endl;
            ans += Cnt(colSum, k, pre, n);
        }
    }
    cout << ans << "\n";
}


void ABC_462_D()
{
    int i;
    int n, d;

    cin >> n >> d;

    vector<vector<int>> p(n + 1, vector<int>(2));
    vector<int> x(1000001, 0);
    vector<int> diff(1000002);

    // 对于可能的案发时间 x 
    // x >= p[i][0], x + d <= p[i][1] ->  p[i][0] <= x <= p[i][1] - d
    for (i = 1; i <= n; i++) {
        cin >> p[i][0] >> p[i][1];
        if (p[i][1] - d >= p[i][0]) {
            diff[p[i][0]]++;
            diff[p[i][1] - d + 1]--;
        }
    }
    x[0] = diff[0];
    for (i = 1; i <= 1000000; i++) {
        x[i] = x[i - 1] + diff[i];
    }
    long long ans = 0;
    for (i = 0; i <= 1000000; i++) {
        if (x[i] > 1) {
            ans += (x[i] - 1) * 1ll * x[i] / 2;
        }
    }

    cout << ans << "\n";
}


void ABC_463_E()
{
    // 如果要使用传送门, 那么只会使用一次
    // 不妨把这对传送门抽象为一个虚拟节点p, i到p的距离为xi, p到所有其他节点为xj + y
    int i;
    int n, m;
    int u, v;
    long long t, y;
    cin >> n >> m >> y;
    vector<vector<pair<int, long long>>> edges(n + 2);
    for (i = 0; i < m; i++) {
        cin >> u >> v >> t;
        edges[u].emplace_back(v, t);
        edges[v].emplace_back(u, t);
    }
    vector<long long> x(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> x[i];
        edges[i].emplace_back(n + 1, x[i]);
        edges[n + 1].emplace_back(i, y + x[i]);
    }

    long long inf = LLONG_MAX / 4;
    vector<long long> dist(n + 2, inf);
    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;

    dist[1] = 0;
    pq.push({0, 1});
    while (!pq.empty()) {
        auto [d, cur] = pq.top();
        pq.pop();
        if (dist[cur] < d) {
            continue;
        }
        for (auto& [next, val] : edges[cur]) {
            if (d + val < dist[next]) {
                dist[next] = val + d;
                pq.push({dist[next], next});
            }
        }
    }

    for (i = 2; i <= n; i++) {
        cout << dist[i] << " ";
    }
    cout << "\n";
}
void ABC_463_E_2() // 另一种思路, 考虑假如传送门后dist改变的节点, 再做一次dijkstra
{
    // 如果要使用传送门, 那么只会使用一次
    int i;
    int n, m;
    int u, v;
    long long t, y;
    cin >> n >> m >> y;
    vector<vector<pair<int, long long>>> edges(n + 1);
    for (i = 0; i < m; i++) {
        cin >> u >> v >> t;
        edges[u].emplace_back(v, t);
        edges[v].emplace_back(u, t);
    }
    vector<long long> x(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> x[i];
    }

    long long inf = LLONG_MAX / 4;
    vector<long long> dist(n + 1, inf);
    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;

    dist[1] = 0;
    pq.push({0, 1});
    while (!pq.empty()) {
        auto [d, cur] = pq.top();
        pq.pop();
        if (dist[cur] < d) {
            continue;
        }
        for (auto& [next, val] : edges[cur]) {
            if (d + val < dist[next]) {
                dist[next] = val + d;
                pq.push({dist[next], next});
            }
        }
    }

    long long minFrom = LLONG_MAX;
    for (i = 1; i <= n; i++) {
        minFrom = min(minFrom, dist[i] + x[i]);
    }

    for (i = 2; i <= n; i++) {
        if (dist[i] > minFrom + y + x[i]) {
            dist[i] = minFrom + y + x[i];
            pq.push({dist[i], i});
        }
    }
    while (!pq.empty()) {
        auto [d, cur] = pq.top();
        pq.pop();
        if (dist[cur] < d) {
            continue;
        }
        for (auto& [next, val] : edges[cur]) {
            if (d + val < dist[next]) {
                dist[next] = val + d;
                pq.push({dist[next], next});
            }
        }
    }
    for (i = 2; i <= n; i++) {
        cout << dist[i] << " ";
    }
    cout << "\n";
}


// 交互题
string query_ABC_466_C(int l, int r)
{
    cout << "? " << l << " " << r << "\n";
    cout.flush();
    string res;
    cin >> res;
    return res;
}
void ABC_466_C()
{
    int i;
    int n;
    long long ans = 0;
    int left, right;

    cin >> n;

    left = 1;
    right = 2;
    while (left <= n) {
        if (query_ABC_466_C(left, right) == "Yes") {
            right++;
            if (right > n) {
                break;
            }
        } else {
            ans += right - 1 - left;
            left++;
            if (right == left) {
                right++;
                if (right > n) {
                    break;
                }
            }
        }
    }
    long long len = right - 1 - left;
    ans += (len + 1) * len / 2;
    cout << "! " << ans << "\n";
    cout.flush();
}


void ABC_466_E()
{
    int i, j;
    int n, k;
    long long ans = 0;
    cin >> n >> k;
    vector<long long> a(n + 1), b(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> a[i] >> b[i];
    }

    if (k >= n) {
        for (i = 1; i <= n; i++) {
            ans += max(a[i], b[i]);
        }
        cout << ans << "\n";
        return;
    }

    long long inf = -1e18;
    // dp[i][k][0 ~ 1] - 前i个数, 已翻转了k个, 当前是否在翻转的子数组中
    vector<vector<vector<long long>>> dp(n + 1, vector<vector<long long>>(k + 1, 
        vector<long long>(2, inf)));

    dp[0][0][0] = 0;
    for (i = 1; i <= n; i++) {
        for (j = 0; j <= k; j++) {
            dp[i][j][0] = max(dp[i - 1][j][0], dp[i - 1][j][1]) + a[i]; // 不翻转
            if (j + 1 <= k) {
                dp[i][j + 1][1] = max(dp[i - 1][j][1], dp[i - 1][j][0]) + b[i]; // 翻转, 创建新组
            }
            if (dp[i - 1][j][1] != inf) {
               dp[i][j][1] = max(dp[i][j][1], dp[i - 1][j][1] + b[i]); // 翻转, 不建新组
            }
        }
    }
    for (i = 0; i <= k; i++) {
        ans = max({ans, dp[n][i][0], dp[n][i][1]});
    }
    cout << ans << "\n";
}


void AWC_116_D()
{
    int i;
    int n, m;
    long long maxW, maxP;
    cin >> n >> m;

    vector<pair<long long, long long>> vp(n);

    maxW = 0;
    for (i = 0; i < n; i++) {
        cin >> vp[i].first >> vp[i].second;
        maxW = max(maxW, vp[i].first);
    }
    vector<long long> p(m);
    maxP = 0;
    for (i = 0; i < m; i++) {
        cin >> p[i];
        maxP = max(maxP, p[i]);
    }

    if (maxP > maxW) {
        cout << "-1\n";
        return;
    }

    sort(vp.begin(), vp.end());
    sort(p.begin(), p.end());

    int idx;
    long long left, right, mid;
    long long curT;

    left = 1;
    right = 1e18;
    while (left <= right) {
        mid = (right - left) / 2 + left;
        // cout << left << " " << right << " " << mid << "\n";
        curT = 0;
        idx = 0;
        for (i = 0; i < m; i++) {
            if (p[i] <= vp[idx].first) {
                if (curT + vp[idx].second <= mid) {
                    curT += vp[idx].second;
                    // cout << curT << "\n";
                } else {
                    idx++;
                    if (idx == n) {
                        break;
                    }
                    curT = 0;
                    i--;
                }
            } else {
                idx++;
                if (idx == n) {
                    break;
                }
                curT = 0;
                i--;
            }
        }
        if (i == m) {
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    cout << left << "\n";
}


void AWC_120_E()
{
    int i, j, k;
    int n, q;
    string p;

    cin >> n >> q >> p;

    vector<string> s(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> s[i];
    }

    // 考虑到字符串字符只有H、M、L, 为避免哈希冲突, 采用双哈希
    long long base1 = 131;
    long long base2 = 13331;
    int mod1 = 1e9 + 7;
    int mod2 = 1e9 + 9;

    // P的正序字符串哈希和逆序字符串哈希
    int len = p.size();
    vector<vector<long long>> hashCode(len, vector<long long>(2, 0)), hashCode_r(len, vector<long long>(2, 0));

    hashCode[0][0] = p[0] - 'A' + 1;
    hashCode[0][1] = p[0] - 'A' + 1;
    for (i = 1; i < len; i++) {
        hashCode[i][0] = (hashCode[i - 1][0] * base1 + p[i] - 'A' + 1) % mod1;
        hashCode[i][1] = (hashCode[i - 1][1] * base2 + p[i] - 'A' + 1) % mod2;
    }
    hashCode_r[len - 1][0] = p[len - 1] - 'A' + 1;
    hashCode_r[len - 1][1] = p[len - 1] - 'A' + 1;
    for (i = len - 2; i >= 0; i--) {
        hashCode_r[i][0] = (hashCode_r[i + 1][0] * base1 + p[i] - 'A' + 1) % mod1;
        hashCode_r[i][1] = (hashCode_r[i + 1][1] * base2 + p[i] - 'A' + 1) % mod2;
    }

    // 同时预处理s[i]的所有长度为len的子字符串的字符串哈希
    long long cur1, cur2;
    vector<map<pair<long long, long long>, int>> sHashCode(n + 1);
    for (i = 1; i <= n; i++) {
        if (s[i].size() < len) {
            continue;
        }
        cur1 = cur2 = 0;
        for (j = 0; j < len; j++) {
            cur1 = (cur1 * base1 + (s[i][j] - 'A' + 1)) % mod1;
            cur2 = (cur2 * base2 + (s[i][j] - 'A' + 1)) % mod2;
        }

        sHashCode[i][{cur1, cur2}]++;

        int size = s[i].size();
        for (j = len; j < size; j++) {
            cur1 = ((cur1 + mod1 - (s[i][j - len] - 'A' + 1) * FastPow(base1, len - 1, mod1) % mod1) * base1 % mod1 +
                (s[i][j] - 'A' + 1)) % mod1;

            cur2 = ((cur2 + mod2 - (s[i][j - len] - 'A' + 1) * FastPow(base2, len - 1, mod2) % mod2) * base2 % mod2 +
                (s[i][j] - 'A' + 1)) % mod2;

            sHashCode[i][{cur1, cur2}]++;
        }
    }

    int idx, l, r;
    long long p1, p2;
    for (k = 0; k < q; k++) {
        cin >> idx >> l >> r;

        // 对于区间[l - 1, r - 1] 取反, 用hashCode_r 和hashCode 拼接
        l--;
        r--;

        if (l == 0) {
            if (r == len - 1) {
                p1 = hashCode_r[0][0];
                p2 = hashCode_r[0][1];
            } else {
                p1 = ((hashCode_r[0][0] + mod1 - hashCode_r[r + 1][0] * FastPow(base1, r + 1, mod1) % mod1) * FastPow(base1, len - r - 1, mod1) % mod1 + 
                    hashCode[len - 1][0] + mod1 - hashCode[r][0] * FastPow(base1, len - r - 1, mod1) % mod1) % mod1;
                p2 = ((hashCode_r[0][1] + mod2 - hashCode_r[r + 1][1] * FastPow(base2, r + 1, mod2) % mod2) * FastPow(base2, len - r - 1, mod2) % mod2 + 
                    hashCode[len - 1][1] + mod2 - hashCode[r][1] * FastPow(base2, len - r - 1, mod2) % mod2) % mod2;
            }
        } else {
            if (r == len - 1) {
                p1 = (hashCode[l - 1][0] * FastPow(base1, len - l, mod1) + hashCode_r[l][0]) % mod1;
                p2 = (hashCode[l - 1][1] * FastPow(base2, len - l, mod2) + hashCode_r[l][1]) % mod2;
            } else {
                p1 = (hashCode[l - 1][0] * FastPow(base1, len - l, mod1) + 
                    ((hashCode_r[l][0] + mod1 - hashCode_r[r + 1][0] * FastPow(base1, r - l + 1, mod1)) % mod1) * FastPow(base1, len - r - 1, mod1) % mod1 + 
                        hashCode[len - 1][0] + mod1 - hashCode[r][0] * FastPow(base1, len - r - 1, mod1) % mod1) % mod1;
                p2 = (hashCode[l - 1][1] * FastPow(base2, len - l, mod2) + 
                    ((hashCode_r[l][1] + mod2 - hashCode_r[r + 1][1] * FastPow(base2, r - l + 1, mod2)) % mod2) * FastPow(base2, len - r - 1, mod2) % mod2 + 
                        hashCode[len - 1][1] + mod2 - hashCode[r][1] * FastPow(base2, len - r - 1, mod2) % mod2) % mod2;
            }
        }

        if (sHashCode[idx].count({p1, p2})) {
            cout << sHashCode[idx][{p1, p2}] << "\n";
        } else {
            cout << "0\n";
        }
    }
}


void AWC_123_E()
{
    int i, j, z;
    int n, m, k;
    int u, v, w;
    int num, no;
    long long t;
    cin >> n >> m >> k >> t;

    vector<vector<pair<int, long long>>> edges(n + 1);
    for (i = 0; i < m; i++) {
        cin >> u >> v >> w;
        edges[u].push_back({v, w});
    }
    vector<vector<int>> missions(k + 1);
    vector<long long> p(k + 1);
    // 所有missions里的城市集合, 加上出发城市1 不超过15
    set<int> s;
    s.emplace(1);
    for (i = 1; i <= k; i++) {
        cin >> num;
        for (j = 0; j < num; j++) {
            cin >> no;
            s.emplace(no);
            missions[i].emplace_back(no);
        }
        cin >> p[i];
    }

    // 对每个"重要城市"的mask位置进行关系对应
    int len = s.size();
    unordered_map<int, int> cityidx; // 城市编号对应下标
    vector<int> idx(len); // 下标对应的城市编号
    i = 0;
    for (auto it : s) {
        cityidx[it] = i;
        idx[i] = it;
        i++;
    }

    long long inf = 1e15;
    vector<vector<long long>> dist(len, vector<long long>(len, inf));

    for (i = 0; i < len; i++) {
        // 从每个城市出发计算最短距离
        int cur = idx[i];
        priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;
        vector<long long> d(n + 1, inf);

        pq.push({0, cur});
        d[cur] = 0;
        while (!pq.empty()) {
            auto [val, cur] = pq.top();
            pq.pop();
            if (d[cur] < val) {
                continue;
            }
            for (auto& [next, v] : edges[cur]) {
                if (val + v < d[next]) {
                    d[next] = val + v;
                    pq.push({val + v, next});
                }
            }
        }
        for (j = 1; j <= n; j++) {
            if (cityidx.count(j)) {
                dist[i][cityidx[j]] = d[j];
            }
        }
    }

    /* for (i = 0; i < len; i++) {
        for (j = 0; j < len; j++) {
            cout << idx[i] << " -> " << idx[j] << " : " << dist[i][j] << "\n";
        }
    } */

    // dp[mask][i] - 形成mask且停留在城市idx[i]的最少花费时间
    vector<vector<long long>> dp(1 << len, vector<long long>(len, inf));

    // 城市1对应下标0, mask = 1
    dp[1][0] = 0;
    for (i = 1; i < (1 << len); i++) {
        for (j = 0; j < len; j++) {
            if (dp[i][j] >= inf || ((i & 1 << j) == 0)) {
                continue;
            }
            for (z = 0; z < len; z++) {
                if ((i & 1 << z) == 1 << z) { // 重复访问
                    continue;
                }
                auto n_mask = (i | 1 << z);
                dp[n_mask][z] = min(dp[n_mask][z], dp[i][j] + dist[j][z]);
            }
        }
    }

    // 枚举mask和missions
    vector<int> missionsMask(k + 1);
    for (z = 1; z <= k; z++) {
        auto mask = 0;
        for (auto s : missions[z]) {
            mask |= 1 << cityidx[s];
        }
        missionsMask[z] = mask;
    }

    long long ans = 0;
    long long sum;
    for (i = 1; i < (1 << len); i++) {
        for (j = 0; j < len; j++) {
            if (dp[i][j] > t) {
                continue;
            }
            sum = 0;
            for (z = 1; z <= k; z++) {
                if ((i & missionsMask[z]) == missionsMask[z]) {
                    sum += p[z];
                }
            }
            ans = max(ans, sum);
        }
    }
    cout << ans << "\n";
}


void AWC_127_D()
{
    int i;
    int n, m;
    int u, v, c;
    long long k;

    cin >> n >> m >> k;

    vector<vector<pair<int, long long>>> edges(n + 1);

    // 最小生成树, Prim
    int cnt;
    long long ans = 0;

    for (i = 0; i < m; i++) {
        cin >> u >> v >> c;
        edges[u].push_back({v, c});
        edges[v].push_back({u, c});
    }

    vector<bool> visited(n + 1, false);
    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;

    cnt = 0;
    ans = 0;
    pq.push({0, 1});
    long long maxVal = 0;
    while (cnt < n) {
        auto [d, cur] = pq.top();
        pq.pop();
        if (visited[cur]) {
            continue;
        }
        visited[cur] = true;
        ans += d;
        maxVal = max(maxVal, d);
        cnt++;
        for (auto [next, val] : edges[cur]) {
            if (!visited[next]) {
                pq.push({val, next});
            }
        }
    }
    ans += k * maxVal;
    cout << ans << "\n";
}


void AWC_127_E()
{
    int i, k;
    int l, m;
    string s, t;

    cin >> l >> m >> s >> t;

    // 分别求s, t的前后缀 正序字符串哈希
    long long base = 13331;
    int mod = 1e9 + 7;

    vector<long long> prefixS(l);
    prefixS[0] = s[0] - '0' + 1;
    for (i = 1; i < l; i++) {
        prefixS[i] = (prefixS[i - 1] * base + s[i] - '0' + 1) % mod;
    }

    vector<long long> prefixT(m);
    prefixT[0] = t[0] - '0' + 1;
    for (i = 1; i < m; i++) {
        prefixT[i] = (prefixT[i - 1] * base + t[i] - '0' + 1) % mod;
    }

    vector<long long> suffixS(l);
    suffixS[l - 1] = s[l - 1] - '0' + 1;
    for (i = l - 2; i >= 0; i--) {
        suffixS[i] = (suffixS[i + 1] + FastPow(base, l - i - 1, mod) * (s[i] - '0' + 1)) % mod;
    }

    vector<long long> suffixT(m);
    suffixT[m - 1] = t[m - 1] - '0' + 1;
    for (i = m - 2; i >= 0; i--) {
        suffixT[i] = (suffixT[i + 1] + FastPow(base, m - i - 1, mod) * (t[i] - '0' + 1)) % mod;
    }

    int ans = 0;
    // s + t
    for (k = 0; k < l; k++) {
        if (prefixT[k] == suffixS[l - 1 - k]) {
            ans = max(ans, k + 1);
        }
    }
    // t + s
    for (k = 0; k < l; k++) {
        if (prefixS[k] == suffixT[m - 1 - k]) {
            ans = max(ans, k + 1);
        }
    }

    cout << ans << "\n";
}


void AWC_129_D()
{
    int i, j;
    int h, w;
    int start, end;
    cin >> h >> w;
    vector<string> g(h);

    for (i = 0; i < h; i++) {
        cin >> g[i];
        for (j = 0; j < w; j++) {
            if (g[i][j] == 'S') {
                start = i * w + j;
            }
            if (g[i][j] == 'G') {
                end = i * w + j;
            }
        }
    }

    int direction[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    int inf = 0x3f3f3f3f;
    vector<vector<int>> dist(h, vector<int>(w, inf));

    dist[start / w][start % w] = 0;
    // 0 - 1 bfs 要保证队列有序性从而提高效率, 对于cost = 0, push_front; cost = 1, push_back
    deque<pair<int, int>> q;
    q.push_back({0, start});
    while (!q.empty()) {
        auto [val, pos] = q.front();
        q.pop_front();
        auto r = pos / w;
        auto c = pos % w;

        if (dist[r][c] < val) {
            continue;
        }

        for (int i = 0; i < 4; i++) {
            auto nr = r + direction[i][0];
            auto nc = c + direction[i][1];

            if (nr < 0 || nr >= h || nc < 0 || nc >= w || g[nr][nc] == 'B') {
                continue;
            }
            auto npos = nr * w + nc;
            if (g[nr][nc] == 'P') {
                if (dist[nr][nc] > val + 1) {
                    dist[nr][nc] = val + 1;
                    q.push_back({val + 1, npos});
                }
            } else {
                 if (val < dist[nr][nc]) {
                    dist[nr][nc] = val;
                    q.push_front({val, npos});
                }
            }
        }
    }

    int ans = dist[end / w][end % w];
    cout << (ans == inf ? -1 : ans) << "\n";
}


void AWC_131_E()
{
    long long n;
    int k; // <= 153

    cin >> n >> k;

    auto f = [&](long long n) -> long long {
        string t = to_string(n);
        int len = t.size();
        long long dp[19][10][2][2][154];
        memset (dp, -1, sizeof(dp));
        // 位置 - 上一个数 - 是否紧贴 - 是否前导0 - "fluctuation value"(数字数位间差的绝对值之和)
        auto dfs = [&](auto&& self, int pos, int prev_num, int state1, int state2, int sum) -> long long {
            if (pos == len) {
                if (state2) {
                    return 0;
                }
                if (sum == k) {
                    return 1;
                } else {
                    return 0;
                }
            }
            if (dp[pos][prev_num][state1][state2][sum] != -1) {
                return dp[pos][prev_num][state1][state2][sum];
            }

            int d;
            int end;

            if (state1) {
                end = t[pos] - '0';
            } else {
                end = 9;
            }
            int n_state1, n_state2, n_sum;
            long long ans = 0;
            for (d = 0; d <= end; d++) {
                if (state1) {
                    if (d != t[pos] - '0') {
                        n_state1 = 0;
                    } else {
                        n_state1 = 1;
                    }
                } else {
                    n_state1 = state1;
                }

                if (state2) {
                    if (d == 0) {
                        n_state2 = 1;
                        ans += self(self, pos + 1, 0, n_state1, n_state2, sum);
                    } else {
                        n_state2 = 0;
                        ans += self(self, pos + 1, d, n_state1, n_state2, sum);
                    }
                } else { // 不含前导零
                    n_state2 = state2;
                    if (pos == 0) {
                        ans += self(self, pos + 1, d, n_state1, n_state2, sum);
                    } else {
                        n_sum = sum + abs(d - prev_num);
                        if (n_sum > k) {
                            continue;
                        }
                        ans += self(self, pos + 1, d, n_state1, n_state2, n_sum);
                    }
                }
            }
            dp[pos][prev_num][state1][state2][sum] = ans;
            return ans;
        };

        return dfs(dfs, 0, 0, 1, 1, 0);
    };

    cout << f(n) << "\n";
}


void AWC_132_D()
{
    int i, j;
    int n, q;
    int u, v;
    cin >> n >> q;

    vector<int> h(n + 1);
    vector<vector<int>> edges(n + 1);

    for (i = 1; i <= n; i++) {
        cin >> h[i];
    }
    int p;
    for (i = 2; i <= n; i++) {
        cin >> p;
        edges[p].emplace_back(i);
        edges[i].emplace_back(p);
    }

    // 最长下降子序列
    auto CalcLDS = [](vector<int>& seq) -> int {
        int i;
        int n = seq.size();
        int left, right, mid;
        vector<int> higher;

        for (i = 0; i < n; i++) {
            if (higher.empty()) {
                higher.emplace_back(seq[i]);
                continue;
            }
            if (seq[i] < higher.back()) {
                higher.emplace_back(seq[i]);
                continue;
            }

            left = 0;
            right = higher.size() - 1;
            while (left <= right) {
                mid = (right - left) / 2 + left;
                if (higher[mid] <= seq[i]) {
                    right = mid - 1;
                } else {
                    left = mid + 1;
                }
            }
            higher[left] = seq[i];
        }

        return higher.size();
    };

    BinaryLiftingLCA bll(edges, 1);
    vector<int> route, seq;
    for (i = 0; i < q; i++) {
        cin >> u >> v;
        route = bll.getPath(u, v);
        auto len = route.size();
        seq.clear();
        for (j = 0; j < len; j++) {
            seq.emplace_back(h[route[j]]);
        }
        cout << CalcLDS(seq) << "\n";
    }
}


void AWC_134_D()
{
    int i, j, k;
    int n, m, q;
    cin >> n >> m >> q;

    long long ans;
    int h;
    long long v;
    vector<pair<int, long long>> vp;
    for (i = 0; i < n; i++) {
        cin >> h >> v;
        vp.push_back({h, v});
    }

    // dp[l][r][w] - [l, r] 预算w的最大满意值
    vector<vector<vector<long long>>> dp(n, vector<vector<long long>>(n, vector<long long>(m + 1, 0)));
    for (i = 0; i < n; i++) {
        for (j = 0; j <= m; j++) {
            if (j >= vp[i].first) {
                dp[i][i][j] = vp[i].second;
            }
        }
    }
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            dp[i][j] = dp[i][j - 1];
            for (k = m; k >= vp[j].first; k--) {
                dp[i][j][k] = max(dp[i][j][k], dp[i][j][k - vp[j].first] + vp[j].second);
            }
        }
    }
    int l, r, x;
    for (i = 0; i < q; i++) {
        cin >> l >> r >> x;
        l--;
        r--;
        cout << dp[l][r][x] << "\n";
    }
}


void AWC_136_C()
{
    int i, j;
    int n;
    cin >> n;
    vector<int> h(n + 1);
    vector<int> prefixMax(n + 1, 0);
    for (i = 1; i <= n; i++) {
        cin >> h[i];
        prefixMax[i] = max(prefixMax[i - 1], h[i]);
    }
    if (n <= 2) {
        cout << n - 1 << "\n";
        return;
    }

    vector<int> visible(n + 1, 0);

    visible[1] = 1;
    int cur = h[1];
    int cnt = 1;
    for (i = 2; i <= n; i++) {
        if (h[i] > cur) {
            visible[i] = 1;
            cur = h[i];
            cnt++;
        }
    }
    if (cnt == n) {
        cout << n - 1 << "\n";
        return;
    }

    int base = cnt;
    int ans = base;
    int gain;
    for (i = 1; i <= n; i++) {
        if (visible[i] == 0) {
            continue;
        }
        auto cur = prefixMax[i - 1];
        j = i + 1;
        gain = 0;
        while (j <= n && visible[j] != 1) {
            if (h[j] > cur) {
                gain++;
                cur = h[j];
            }
            j++;
        }
        ans = max(ans, base - 1 + gain);
    }
    cout << ans << "\n";
}


void AWC_141_E()
{
    int i, j, k;
    int n;

    cin >> n;
    vector<long long> c(n);
    vector<vector<long long>> w(n, vector<long long>(n));

    for (i = 0; i < n; i++) {
        cin >> c[i];
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            cin >> w[i][j];
        }
    }

    int size = 1 << n;
    // dp[i][j] - 达成二进制状态为i且最后一个建筑是j的最小cost
    vector<vector<long long>> dp(size, vector<long long>(n, LLONG_MAX));

    // 预处理不同剩余建筑的offset
    vector<vector<long long>> offsets(n, vector<long long>(size, 0));
    for (i = 0; i < n; i++) {
        for (j = 1; j < size; j++) {
            for (k = 0; k < n; k++) {
                if ((1 << k & j) == 1 << k) {
                    offsets[i][j] += w[i][k];
                }
            }
        }
    }
    for (i = 0; i < n; i++) {
        dp[1 << i][i] = c[i] + offsets[i][(size - 1) ^ (1 << i)];
    }

    for (i = 1; i < size; i++) {
        for (j = 0; j < n; j++) {
            if (dp[i][j] == LLONG_MAX) {
                continue;
            }
            for (k = 0; k < n; k++) {
                if ((i & 1 << k) != 0) {
                    continue;
                }
                auto n_mask = (i | 1 << k);

                dp[n_mask][k] = min(dp[n_mask][k], dp[i][j] + c[k] + offsets[k][(size - 1) ^ n_mask]);
            }
        }
    }
    long long ans = LLONG_MAX;
    for (i = 0; i < n; i++) {
        ans = min(ans, dp[size - 1][i]);
    }

    cout << ans << "\n";
}


void AWC_142_E()
{
    int i, k;
    int n;
    long long m;

    cin >> n >> m;
    vector<long long> w(n);

    for (i = 0; i < n; i++) {
        cin >> w[i];
    }

    int size = 1 << n;
    int inf = n + 1;
    // dp[i] - 达成二进制状态为i时 -> {使用的货车数, 最后一辆货车剩余空间}
    vector<pair<int, long long>> dp(size, {inf, -1});

    for (i = 0; i < n; i++) {
        dp[1 << i] = {1, m - w[i]};
    }

    for (i = 1; i < size; i++) {
        if (dp[i].first == inf) {
            continue;
        }
        for (k = 0; k < n; k++) {
            if ((i & 1 << k) != 0) {
                continue;
            }
            auto n_mask = (i | 1 << k);
            if (dp[i].second < w[k]) {
                if (dp[n_mask].first > dp[i].first + 1) {
                    dp[n_mask] = {dp[i].first + 1, m - w[k]};
                } else if (dp[n_mask].first == dp[i].first + 1) {
                    dp[n_mask].second = max(dp[n_mask].second, m - w[k]);
                }
            } else {
                if (dp[n_mask].first > dp[i].first) {
                    dp[n_mask] = {dp[i].first, dp[i].second - w[k]};
                } else if (dp[n_mask].first == dp[i].first) {
                    dp[n_mask].second = max(dp[n_mask].second, dp[i].second - w[k]);
                }
            }
        }
    }

    cout << dp[size - 1].first << "\n";
}


void AWC_144_D()
{
    int i;
    int n, t;

    cin >> n;

    vector<int> visited(n + 1, 0);
    vector<vector<int>> edges(n + 1);

    // 找环的数量
    for (i = 0; i < n; i++) {
        cin >> t;
        edges[i + 1].emplace_back(t);
    }

    int ans = n;
    int cnt;
    auto dfs = [&](auto&& self, int cur) -> void {
        visited[cur] = 1;
        for (auto next : edges[cur]) {
            if (visited[next] == 1) {
                cnt++; // 继续走下去
            } else if (visited[next] == 0) {
                self(self, next);
            }
        }
        visited[cur] = 2;
    };
    for (i = 1; i <= n; i++) {
        if (visited[i]) {
            continue;
        }
        cnt = 0;
        dfs(dfs, i);
        ans -= cnt;
    }
    cout << ans << "\n";
}


void AWC_148_E()
{
    int i, j, z, p;
    int n, m, k;

    cin >> n >> m >> k;

    vector<int> cType(n + 1);
    for (i = 1; i <= n; i++) {
        cin >> cType[i];
    }

    vector<vector<long long>> cost(n + 2, vector<long long>(n + 2));
    for (i = 0; i <= n; i++) {
        for (j = i + 1; j <= n + 1; j++) {
            cin >> cost[i][j];
        }
    }

    int mask = (1 << m);
    long long inf = 1e15;
    // dp[i][k][mask] - 前进到i处, 共经过k个检查点, 形成mask的最小cost
    vector<vector<vector<long long>>> dp(n + 1, vector<vector<long long>>(n + 1, vector<long long>(mask, inf)));

    for (i = 1; i <= n; i++) {
        // 直接到检查点i
        auto n_mask = (1 << (cType[i] - 1));
        dp[i][1][n_mask] = min(dp[i][1][n_mask], cost[0][i]);

        for (j = i - 1; j > 0; j--) {
            for (z = 1; z <= j; z++) {
                for (p = 0; p < mask; p++) {
                    if (dp[j][z][p] == inf) {
                        continue;
                    }
                    n_mask = (p ^ (1 << (cType[i] - 1)));
                    dp[i][z + 1][n_mask] = min(dp[i][z + 1][n_mask], dp[j][z][p] + cost[j][i]);
                }
            }
        }
    }

    long long ans = inf;
    // 可以不经过任何一个checkpoint
    if (k == 0) {
        ans = cost[0][n + 1];
    }
    // 从最后一个checkpoint到山顶
    for (i = 1; i <= n; i++) {
        for (j = k; j <= n; j++) {
            ans = min(ans, dp[i][j][0] + cost[i][n + 1]);
        }
    }
    cout << (ans == inf ? -1 : ans) << "\n";
}


void AWC_149_E()
{
    // 与AWC_123_E类似
    int i, j, z;
    int n, m, k;
    int u, v;
    long long inf = 1e16;
    long long w;

    cin >> n >> m >> k;

    vector<vector<pair<int, long long>>> edges(n + 1);

    for (i = 0; i < m; i++) {
        cin >> u >> v >> w;
        edges[u].push_back({v, w});
        edges[v].push_back({u, w});
    }

    int c;
    vector<int> no(k);
    for (i = 0; i < k; i++) {
        cin >> c;
        no[i] = c;
    }

    vector<long long> d;
    // 每个ci之间的相互最小距离
    vector<vector<long long>> dist(k, vector<long long>(k));

    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;

    // 每个ci到n的最小距离
    vector<long long> last(k);
    for (i = 0; i < k; i++) {
        pq.push({0, no[i]});
        d.assign(n + 1, inf);
        d[no[i]] = 0;
        while (!pq.empty()) {
            auto [val, cur] = pq.top();
            pq.pop();
            if (val > d[cur]) {
                continue;
            }
            for (auto [next, value] : edges[cur]) {
                if (d[next] > val + value) {
                    d[next] = val + value;
                    pq.push({d[next], next});
                }
            }
        }
        for (j = 0; j < k; j++) {
            dist[i][j] = d[no[j]];
        }
        last[i] = d[n];
    }

    // 从起点1到每个ci的最小距离
    vector<long long> first(k);
    d.assign(n + 1, inf);
    pq.push({0, 1});
    d[1] = 0;
    while (!pq.empty()) {
        auto [val, cur] = pq.top();
        pq.pop();
        if (val > d[cur]) {
            continue;
        }
        for (auto [next, value] : edges[cur]) {
            if (d[next] > val + value) {
                d[next] = val + value;
                pq.push({d[next], next});
            }
        }
    }
    for (i = 0; i < k; i++) {
        first[i] = d[no[i]];
    }

    int mask = 1 << k;
    // dp[mask][i] 行进到mask状态且最后一个点是no[i]的最小距离
    vector<vector<long long>> dp(mask, vector<long long>(k, inf));
    for (i = 0; i < k; i++) {
        dp[1 << i][i] = first[i];
    }
    for (i = 1; i < mask; i++) {
        for (j = 0; j < k; j++) {
            if (dp[i][j] == inf) {
                continue;
            }
            for (z = 0; z < k; z++) {
                if ((i & 1 << z) != 0) {
                    continue;
                }
                auto n_mask = (i | 1 << z);
                dp[n_mask][z] = min(dp[n_mask][z], dp[i][j] + dist[j][z]);
            }
        }
    }
    long long ans = inf;
    // 从i到n
    for (i = 0; i < k; i++) {
        ans = min(ans, dp[mask - 1][i] + last[i]);
    }

    cout << ans << "\n";
}


void ABC_473_D()
{
    int i;
    int n, k;
    cin >> n >> k;
    vector<int> record(n);
    vector<int> maxVal(n + 1, 0);
    // 后缀序列可取最大序列和
    maxVal[n - 1] = k * n;
    for (i = n - 2; i >= 0; i--) {
        maxVal[i] = maxVal[i + 1] + (i + 1) * k;
    }

    auto dfs = [&](auto&& self, int idx, int sum) -> void {
        if (idx == n) {
            if (sum == k) {
                for (auto val : record) {
                    cout << val << ' ';
                }
                cout << "\n";
            }
            return;
        }

        int upper = (k - sum) / (idx + 1);
        int lower = 0;
        // lower的非0取值只可能在取最后一位的时候
        if (k - sum - maxVal[idx + 1] >= 0) {
            lower = (k - sum - maxVal[idx + 1] + idx) / (idx + 1); // 向上取整
        }
        for (int d = lower; d <= upper; d++) {
            auto t = sum + d * (idx + 1);
            record[idx] = d;
            self(self, idx + 1, t);
        }
    };
    dfs(dfs, 0, 0);
}


void AWC_151_D()
{
    int i, j, z;
    int n, m, k;
    long long b;

    cin >> n >> m >> k >> b;

    int d, t;
    long long v;
    long long inf = -1e15;
    vector<vector<long long>> p;
    for (i = 0; i < n; i++) {
        cin >> d >> v >> t;
        p.push_back({t, v, d});
    }

    // dp[i][m] - m天完成i个任务的最大收益
    vector<vector<long long>> dp(n + 1, vector<long long>(m + 1, inf));

    // 按deadline排序
    sort(p.begin(), p.end());

    dp[0][0] = 0;
    for (i = 0; i < n; i++) {
        if (p[i][0] - p[i][2] < 0) {
            continue;
        }
        for (j = i; j >= 0; j--) {
            auto start = p[i][0] - p[i][2];
            for (z = start; z >= 0; z--) {
                auto n_z = z + p[i][2];
                if (dp[j][z] != inf) {
                    dp[j + 1][n_z] = max(dp[j + 1][n_z], dp[j][z] + p[i][1]);
                }
            }
        }
    }

    long long ans = 0;
    for (i = 0; i <= n; i++) {
        for (j = 0; j <= m; j++) {
            if (dp[i][j] == inf) {
                continue;
            }
            ans = max(ans, dp[i][j] + (i >= k ? b : 0));
        }
    }
    cout << ans << "\n";
}


void AWC_156_C()
{
    int i;
    int n, k;
    int t;

    cin >> n >> k;
    vector<int> a(n);
    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    sort(a.begin(), a.end());
    // 如果k = 1, 最大和为t
    t = a[n - 1] - a[0];

    vector<int> diff;
    for (i = 1; i < n; i++) {
        diff.emplace_back(a[i] - a[i - 1]);
    }

    sort(diff.rbegin(), diff.rend());
    for (i = 0; i < k - 1; i++) {
        // 每多一个盒子, 可以把间距最大作为两个盒子的分割点, 同时t减去diff[i]
        t -= diff[i];
    }

    cout << t << "\n";
}


void AWC_157_E()
{
    // Kosaraju 求强连通分量 scc
    int i;
    int n, m;
    int u, v;

    cin >> n >> m;
    vector<vector<int>> edges(n + 1);
    vector<vector<int>> edges_r(n + 1); // 反向图
    vector<long long> w(n + 1), t(n + 1);

    for (i = 1; i <= n; i++) {
        cin >> w[i];
    }
    for (i = 1; i <= n; i++) {
        cin >> t[i];
    }
    for (i = 0; i < m; i++) {
        cin >> u >> v;
        edges[u].emplace_back(v);
        edges_r[v].emplace_back(u);
    }

    vector<bool> visited(n + 1, false);
    vector<int> visitedOrder;
    auto dfs1 = [&](auto&& self, int cur) -> void {
        visited[cur] = true;
        for (auto next : edges[cur]) {
            if (visited[next]) {
                continue;
            }
            self(self, next);
        }
        visitedOrder.emplace_back(cur);
    };

    for (i = 1; i <= n; i++) {
        if (visited[i] == false) {
            dfs1(dfs1, i);
        }
    }

    // for (auto o : visitedOrder) cout << o << " "; cout << "\n";

    // scc_id[i] - 节点i属于额scc编号
    vector<int> scc_id(n + 1, -1);
    // scc_size[id] - 第id的scc的大小
    vector<int> scc_size;

    auto dfs2 = [&](auto&& self, int cur, int id) -> void {
        scc_id[cur] = id;
        scc_size[id]++;
        for (auto next : edges_r[cur]) {
            if (scc_id[next] == -1) {
                self(self, next, id);
            }
        }
    };

    reverse(visitedOrder.begin(), visitedOrder.end());
    int id = 0;
    for (auto node : visitedOrder) {
        if (scc_id[node] != -1) {
            continue;
        }

        scc_size.emplace_back(0);
        dfs2(dfs2, node, id);
        id++;
    }

    // 没有自环, 则要找所有scc_size >= 2 的所有节点
    vector<long long> need(scc_size.size(), 0);
    for (i = 1; i <= n; i++) {
        if (t[i] <= w[i]) {
            continue;
        }
        auto id = scc_id[i];
        if (scc_size[id] == 1) {
            cout << -1 << "\n";
            return;
        }
        need[id] = max(need[id], t[i] - w[i]);
    }
    long long ans = 0;
    for (i = 0; i < scc_size.size(); i++) {
        ans += need[i];
    }
    cout << ans << "\n";
}


void AWC_160_E() // 有问题
{
    int i;
    int n;

    cin >> n;
    vector<int> c(n), h(n);
    unordered_map<int, vector<int>> idx;
    for (i = 0; i < n; i++) {
        cin >> c[i] >> h[i];
        idx[c[i]].emplace_back(i);
    }

    vector<int> l(n), r(n); // l[i] r[i] - 第一个大于h[i]的左右边界
    stack<int> st;

    for (i = 0; i < n; i++) {
        if (st.empty()) {
            st.push(i);
            continue;
        }
        if (h[i] > h[st.top()]) {
            while (!st.empty() && h[i] > h[st.top()]) {
                r[st.top()] = i;
                st.pop();
            }
        }
        st.push(i);
    }

    while (!st.empty()) {
        r[st.top()] = n;
        st.pop();
    }

    for (i = n - 1; i >= 0; i--) {
        if (st.empty()) {
            st.push(i);
            continue;
        }
        if (h[i] > h[st.top()]) {
            while (!st.empty() && h[i] > h[st.top()]) {
                l[st.top()] = i;
                st.pop();
            }
        }
        st.push(i);
    }

    while (!st.empty()) {
        l[st.top()] = -1;
        st.pop();
    }

    for (i = 0; i < n; i++) {
        cout << l[i] << ' ' << r[i] << "\n";
    }

    long long ans = 0;
    for (i = 0; i < n; i++) {
        auto& v = idx[c[i]];
        auto leftRange = max(0, l[i]);
        auto rightRange = min(n - 1, r[i]);

        if (leftRange >= rightRange) {
            continue;
        }
        // v在 [i, rightRange] 包含元素个数
        long long num = upper_bound(v.begin(), v.end(), i) - 
            lower_bound(v.begin(), v.end(), leftRange);

        // ans += num - 1;

        num = upper_bound(v.begin(), v.end(), rightRange) - 
            lower_bound(v.begin(), v.end(), i);

        ans += num - 1;
    }

    cout << ans << "\n";
}


void AWC_161_D()
{
    int i, j;
    int n;

    cin >> n;

    vector<int> a(n);

    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    // dp[l][r][0 ~ 1] - 区间[l, r]Takahashi先/后手能拿到的最大数字
    vector<vector<vector<int>>> dp(n, vector<vector<int>>(n, vector<int>(2)));
    for (i = 0; i < n; i++) {
        for (j = 0; j >= 0; j--) {
            if (i == j) {
                dp[j][i][0] = dp[j][i][1] = a[i];
            } else if (j + 1 == i) {
                dp[j][i][0] = max(a[i], a[j]);
                dp[j][i][1] = min(a[i], a[j]);
            } else {
                dp[j][i][0] = max(dp[j + 1][i][1], dp[j][i - 1][1]);
                dp[j][i][1] = min(dp[j + 1][i][0], dp[j][i - 1][0]);
            }
        }
    }
    cout << dp[0][n - 1][0] << "\n";
}


void AWC_163_D()
{
    int i, j, k, z, y, c;
    int n, p, q;
    int mod = 998244353;
    int m;
    cin >> n >> p >> q >> m;
    vector<vector<int>> a(n, vector<int>(2));
    long long cnt = 0;
    for (i = 0; i < n; i++) {
        cin >> a[i][0] >> a[i][1];
    }
    int x, l, r;
    for (c = 0; c < m; c++) {
        cin >> x >> l >> r;
        a[x - 1][0] = l;
        a[x - 1][1] = r;

        // dp[n][p][q][diff] - 前n个商店两人分别选择p、q家且差值为diff的方案数
        vector<vector<vector<vector<long long>>>> dp(n + 1, 
            vector<vector<vector<long long>>>(p + 1, 
            vector<vector<long long>>(q + 1, 
            vector<long long>(121, 0))));
        dp[0][0][0][60] = 1;
        for (i = 1; i <= n; i++) {
            for (j = 0; j <= p; j++) {
                for (k = 0; k <= q; k++) {
                    for (z = 0; z <= 120; z++) {
                        if (dp[i - 1][j][k][z] == 0) {
                            continue;
                        }
                        dp[i][j][k][z] = (dp[i][j][k][z] + dp[i - 1][j][k][z]) % mod;
                        for (y = a[i - 1][0]; y <= a[i - 1][1]; y++) {
                            if (j + 1 > p) {
                                continue;
                            }
                            dp[i][j + 1][k][z + y] = (dp[i][j + 1][k][z + y] + dp[i - 1][j][k][z]) % mod;
                        }
                        for (y = a[i - 1][0]; y <= a[i - 1][1]; y++) {
                            if (k + 1 > q) {
                                continue;
                            }
                            dp[i][j][k + 1][z - y] = (dp[i][j][k + 1][z - y] + dp[i - 1][j][k][z]) % mod;
                        }
                    }
                }
            }
        }
        cout << dp[n][p][q][60] << "\n";
    }
}


void AWC_166_D()
{
    int i, j;
    int h, w;

    cin >> h >> w;

    vector<vector<long long>> durability(h, vector<long long>(w));
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            cin >> durability[i][j];
        }
    }

    // 转化为多源最短路
    long long inf = 1e18;
    vector<vector<long long>> dp(h, vector<long long>(w, inf));
    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> pq;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            if (i == 0 || i == h - 1 || j == 0 || j == w - 1) {
                dp[i][j] = durability[i][j];
                pq.push({dp[i][j], i * w + j});
            }
        }
    }

    vector<vector<int>> directions = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    while (!pq.empty()) {
        auto [d, pos] = pq.top();
        pq.pop();
        auto r = pos / w;
        auto c = pos % w;
        if (dp[r][c] < d) {
            continue;
        }
        for (i = 0; i < 4; i++) {
            auto nr = r + directions[i][0];
            auto nc = c + directions[i][1];
            if (nr < 0 || nr >= h || nc < 0 || nc >= w) {
                continue;
            }

            if (d + durability[nr][nc] < dp[nr][nc]) {
                dp[nr][nc] = d + durability[nr][nc];
                auto npos = nr * w + nc;
                pq.push({dp[nr][nc], npos});
            }
        }
    }

    int r, c, q;
    cin >> q;
    for (i = 0; i < q; i++) {
        cin >> r >> c;
        r--;
        c--;
        cout << dp[r][c] << "\n";
    }
}


void AWC_169_D()
{
    int i;
    int n, m, k, q;
    int u, v;
    int w;

    cin >> n >> m >> k >> q;

    vector<vector<pair<int, int>>> edges(n + 1);
    vector<pair<int, int>> e;
    for (i = 0; i < m; i++) {
        cin >> u >> v >> w;
        edges[u].push_back({v, w});
        edges[v].push_back({u, w});
        e.push_back({u, v});
    }
    vector<pair<int, int>> queries;
    for (i = 0; i < q; i++) {
        cin >> u >> v;
        queries.push_back({u, v});
    }

    int mask = 1 << m;
    vector<int> b;
    for (i = 0; i < mask; i++) {
        if (popcount((unsigned)i) == k) {
            b.emplace_back(i);
        }
    }

    long long inf = 1e15;
    auto floyd = [&](vector<vector<int>>& banned, vector<vector<long long>>& dist) -> void {
        int i, j, k;

        for (i = 1; i <= n; i++) {
            dist[i][i] = 0;
            for (auto& [v, w] : edges[i]) {
                if (banned[i][v]) {
                    continue;
                }
                dist[i][v] = w;
            }
        }

        for (k = 1; k <= n; k++) {
            for (i = 1; i <= n; i++) {
                if (dist[i][k] == inf) {
                    continue;
                }
                for (j = 1; j <= n; j++) {
                    if (dist[k][j] == inf) {
                        continue;
                    }
                    if (dist[i][k] + dist[k][j] < dist[i][j]) {
                        dist[i][j] = dist[i][k] + dist[k][j];
                    }
                }
            }
        }
    };

    long long ans = 0;
    for (auto val : b) {
        vector<vector<int>> banned(n + 1, vector<int>(n + 1, 0));
        i = 0;
        while (i < m) {
            if (val % 2 == 1) {
                auto [u, v] = e[i];
                banned[u][v] = 1;
                banned[v][u] = 1;
            }
            val >>= 1;
            i++;
        }

        vector<vector<long long>> dist(n + 1, vector<long long>(n + 1, inf));
        floyd(banned, dist);
        long long cur = inf;
        for (auto [u, v] : queries) {
            cur = min(cur, dist[u][v]);
        }
        ans = max(ans, cur);
    }
    if (ans == inf) {
        cout << "INF\n";
    } else {
        cout << ans << "\n";
    }
}


void AWC_186_D()
{
    int i, j;
    int n, m;

    cin >> n >> m;
    vector<long long> x(n);
    for (i = 0; i < n; i++) {
        cin >> x[i];
    }

    long long r, c;
    vector<pair<long long, long long>> p;
    for (i = 0; i < m; i++) {
        cin >> r >> c;
        p.push_back({r, c});
    }

    sort(x.begin(), x.end());

    int idx;
    long long inf = 1e15;
    // dp[i] - 前i个房屋全照亮安装电灯最小成本
    vector<long long> dp(n + 1, inf);

    dp[0] = 0;
    for (i = 1; i <= n; i++) {
        for (j = 0; j < m; j++) {
            auto t = x[i - 1] - p[j].first * 2 - 1; // 注意此处要减一, 避免刚好匹配到左闭区间
            auto it = upper_bound(x.begin(), x.end(), t);
            if (it == x.begin()) {
                idx = 0;
            } else {
                idx = prev(it) - x.begin() + 1; // 其实分支计算的值是一致的
            }
            dp[i] = min(dp[i], dp[idx] + p[j].second);
        }
    }
    cout << dp[n] << '\n';
}


void AWC_186_E()
{
    int i;
    int n, m;
    int u, v;

    cin >> n >> m;

    vector<vector<int>> edges(n + 1);
    vector<vector<int>> edges_r(n + 1); // 反向边
    vector<long long> a(n + 1);
    vector<int> degree(n + 1, 0);

    for (i = 1; i <= n; i++) {
        cin >> a[i];
    }

    for (i = 0; i < m; i++) {
        cin >> u >> v;
        edges[u].emplace_back(v);
        degree[v]++;
        edges_r[v].emplace_back(u);
    }

    long long inf = 1e16;
    vector<long long> dp(n + 1, inf);
    queue<int> q;
    for (i = 1; i <= n; i++) {
        if (degree[i] == 0) {
            dp[i] = a[i];
            q.push(i);
        }
    }

    // 判断环
    if (q.empty()) {
        cout << -1 << "\n";
        return;
    }
    while (!q.empty()) {
        auto cur = q.front();
        q.pop();
        for (auto next : edges[cur]) {
            degree[next]--;
            if (degree[next] == 0) {
                q.push(next);
            }
        }
    }
    for (i = 1; i <= n; i++) {
        if (degree[i] > 0) {
            cout << -1 << "\n";
            return;
        }
    }

    // dp[n] - 完成n课程的最少需要时间
    auto dfs = [&](auto&& self, int cur) -> long long {
        if (dp[cur] != inf) {
            return dp[cur];
        }
        long long ans;
        long long t = 0;
        for (auto next : edges_r[cur]) {
            t = max(t, self(self, next));
        }
        ans = a[cur] + t;
        dp[cur] = ans;
        return ans;
    };

    for (i = 1; i <= n; i++) {
        dfs(dfs, i);
    }

    long long ans = *max_element(dp.begin() + 1, dp.end());
    cout << ans << "\n";
}


void AWC_189_E()
{
    int i, j;
    int n, p1, q1, p2, q2;

    cin >> n >> p1 >> q1 >> p2 >> q2;

    int x, y;
    int inf = 1e9 + 7;
    vector<vector<int>> s, t;
    for (i = 0; i < n; i++) {
        cin >> x >> y;
        s.push_back({x, y});
    }

    for (i = 0; i < n; i++) {
        cin >> x >> y;
        t.push_back({x, y});
    }

    auto bfs = [&](vector<int>& s, vector<int>& t) -> int {
        int inf = 1e9 + 7;
        vector<vector<int>> dist(1001, vector<int>(1001, inf));
        queue<pair<int, int>> q;
        dist[s[0]][s[1]] = 0;
        q.push({s[0], s[1]});
        while (!q.empty()) {
            auto size = q.size();
            for (int i = 0; i < size; i++) {
                auto [x, y] = q.front();
                q.pop();
                auto d = dist[x][y];
                auto nx = p1 * x / q1;
                auto ny = p2 * y / q2;
                if (nx <= 1000 && ny <= 1000 && dist[nx][ny] > d + 1) {
                    dist[nx][ny] = d + 1;
                    q.push({nx, ny});
                }
                if (x + 1 <= 1000 && dist[x + 1][y] > d + 1) {
                    dist[x + 1][y] = d + 1;
                    q.push({x + 1, y});
                }
            }
        }
        return dist[t[0]][t[1]];
    };
    // si -> tj 的最短步数
    vector<vector<int>> cost(n, vector<int>(n));
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            cost[i][j] = bfs(s[i], t[j]);
        }
    }

    // 不需要考虑移动中两颗石子重叠的情况, 可以等效于在重叠之前另外一个石子"继承"了这个石子的行动, 而这个石子停留在重叠处
    int ans = inf;
    // n <= 9, 一共最多有9!种可能的情况
    // 全排列
    vector<int> record(n); // record[i] - si -> t record[i] 的最小步数
    vector<bool> visited(n, false);
    auto dfs = [&](auto&& self, int idx) -> void {
        if (idx == n) {
            int cur = 0;
            bool f = true;
            for (int i = 0; i < n; i++) {
                if (cost[i][record[i]] == inf) {
                    f = false;
                    break;
                }
                cur += cost[i][record[i]];
            }
            if (f) {
                ans = min(ans, cur);
            }
            return;
        }

        for (int i = 0; i < n; i++) {
            if (visited[i]) {
                continue;
            }
            record[idx] = i;
            visited[i] = true;
            self(self, idx + 1);
            visited[i] = false;
        }
    };
    dfs(dfs, 0);

    cout << (ans == inf ? -1 : ans) << "\n";
}


void AWC_196_D()
{
    int i, j;
    int n, k;

    cin >> n >> k;

    vector<vector<long long>> dp(n, vector<long long>(k));
    vector<vector<long long>> c(n, vector<long long>(k));
    for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            cin >> c[i][j];
        }
    }
    // {最小值, 下标}, {次小值, 下标}
    pair<long long, int> p1 = {LLONG_MAX, -1}, p2 = {LLONG_MAX, -1};
    for (j = 0; j < k; j++) {
        dp[0][j] = c[0][j];
        pair<long long, int> cur = {dp[0][j], j};
        if (cur < p1) {
            p2 = p1;
            p1 = cur;
        } else if (cur < p2) {
            p2 = cur;
        }
    }
    for (i = 1; i < n; i++) {
        for (j = 0; j < k; j++) {
            if (p1.second != j) {
                dp[i][j] = p1.first + c[i][j];
            } else {
                dp[i][j] = p2.first + c[i][j];
            }
        }
        p1 = {LLONG_MAX, -1}, p2 = {LLONG_MAX, -1};
        for (j = 0; j < k; j++) {
            pair<long long, int> cur = {dp[i][j], j};
            if (cur < p1) {
                p2 = p1;
                p1 = cur;
            } else if (cur < p2) {
                p2 = cur;
            }
        }
    }
    long long ans = *min_element(dp[n - 1].begin(), dp[n - 1].end());
    cout << ans << "\n";
}


void AWC_197_D()
{
    int i;
    int n;

    cin >> n;

    vector<pair<long long, long long>> p;
    long long x, w;
    long long sum = 0;
    for (i = 0; i < n; i++) {
        cin >> x >> w;
        p.push_back({x, w});
        sum += w;
    }
    if (n == 1) {
        cout << 0 << "\n";
        return;
    }

    sort(p.begin(), p.end());
    long long cur = 0;
    int idx = -1;
    // 求加权中位数
    for (i = 0; i < n; i++) {
        cur += p[i].second;
        if (cur * 2 >= sum) {
            idx = i;
            break;
        }
    }
    long long ans = 0;
    for (i = 0 ; i < n; i++) {
        ans += abs(p[i].first - p[idx].first) * p[i].second;
    }
    cout << ans << "\n";
}


void AWC_201_D()
{
    int i, j, p;
    int n, k, x;
    int mod = 998244353;
    int sum;

    cin >> n >> k >> x;

    vector<int> a(n);

    sum = 0;
    for (i = 0; i < n; i++) {
        cin >> a[i];
        sum += a[i];
    }
    if (k == 0) {
        if (sum >= x) {
            cout << 1 << "\n";
        } else {
            cout << 0 << "\n";
        }
        return;
    }
    // dp[i][j][p] - 前i个物品舍弃j个剩下物品价值为p的方案数
    vector<vector<vector<long long>>> dp(n + 1, vector<vector<long long>>(k + 1, vector<long long>(sum + 1, 0)));
    dp[0][0][0] = 1;
    for (i = 1; i <= n; i++) {
        for (j = 0; j <= k; j++) {
            for (p = 0; p <= sum; p++) {
                if (dp[i - 1][j][p] != 0) {
                    // 不舍弃
                    if (p + a[i - 1] <= sum) {
                        dp[i][j][p + a[i - 1]] = (dp[i][j][p + a[i - 1]] + dp[i - 1][j][p]) % mod;
                    }
                    // 舍弃
                    if (j + 1 <= k) {
                        dp[i][j + 1][p] = (dp[i][j + 1][p] + dp[i - 1][j][p]) % mod;
                    }
                }
            }
        }
    }
    long long ans = 0;
    for (i = x; i <= sum; i++) {
        ans = (ans + dp[n][k][i]) % mod;
    }
    cout << ans << "\n";
}


void AWC_201_E()
{
    int i;
    int n;
    int sum = 0;
    cin >> n;

    vector<int> a(n);
    bitset<100001> dp;

    dp[0] = true;
    for (i = 0; i < n; i++) {
        cin >> a[i];
        sum += a[i];
        dp |= (dp << a[i]);
    }
    int ans = -1;
    for (i = sum / 2; i >= 0; i--) {
        if (dp[i]) {
            ans = abs(sum - i - i);
            break;
        }
    }
    cout << ans << "\n";
}


void AWC_203_D()
{
    int i;
    int n;

    cin >> n;

    vector<int> a(n);
    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    // 从中选取3个数a, b, c, 三个数的gcd(a, b, c) = g, 且三数之和除以g要为偶数
    // 考虑到a, b, c把所有2的公共幂次除掉后, 剩下的数一定要构成 奇 奇 偶的形式
    // 反过来考虑每个数
    // 例如 4 8 8 -> 1 2 2 不满足 每个数拥有的2的次幂分别为 2 3 3
    // 4 4 8 -> 1 1 2 满足 每个数拥有的2的次幂分别为 2 2 3
    // 2 6 8 -> 1 3 4 满足 每个数拥有的2的次幂分别为 1 1 3
    // 要组成满足条件的3元组, 则要满足3个数的2的次幂为 k, k, k + x

    int cur;
    vector<long long> cnt(32, 0);
    for (i = 0; i < n; i++) {
        auto t = a[i];
        cur = 0;
        while (t % 2 == 0) {
            t >>= 1;
            cur++;
        }
        cnt[cur]++;
    }

    vector<long long> suffix(32);
    suffix[31] = cnt[31];
    for (i = 30; i >= 0; i--) {
        suffix[i] = suffix[i + 1] + cnt[i];
    }
    long long ans = 0;
    for (i = 0; i < 31; i++) {
        ans += cnt[i] * (cnt[i] - 1) / 2 * suffix[i + 1];
    }
    cout << ans << "\n";
}


void ABC_486_E()
{
    int i, j, k;
    int n, m;

    cin >> n >> m;

    struct Edge {
        int u, v;
        long long w;
    };

    vector<Edge> edges;
    int u, v;
    long long w;
    for (i = 0; i < m; i++) {
        cin >> u >> v >> w;
        edges.push_back({u, v, w});
        edges.push_back({v, u, w});
    }
    sort(edges.begin(), edges.end(), [](auto& a, auto& b){ 
        return a.w < b.w;
    });

    // dp[i] - 以i结尾的最大增长路径和
    vector<long long> dp(n + 1, 0);
    i = 0;
    while (i < m * 2) {
        j = i;
        while (j < m * 2 && edges[i].w == edges[j].w) {
            j++;
        }
        vector<pair<int, long long>> g;
        for (k = i; k < j; k++) {
            auto [u, v, w] = edges[k];
            g.push_back({v, dp[u] + w});
        }

        for (auto [v, w] : g) {
            dp[v] = max(dp[v], w);
        }
        i = j;
    }
    long long ans = 0;
    for (i = 1; i <= n; i++) {
        ans = max(ans, dp[i]);
    }
    cout << ans << "\n";
}


void AWC_216_E()
{
    int i;
    int n;
    int u, v;
    cin >> n;

    vector<long long> w(n), c(n);
    for (i = 0; i < n; i++) {
        cin >> w[i] >> c[i];
    }
    vector<vector<int>> edges(n);
    for (i = 0; i < n - 1; i++) {
        cin >> u >> v;
        u--;
        v--;
        edges[u].emplace_back(v);
        edges[v].emplace_back(u);
    }

    int bad = 0;
    vector<long long> dp(n);

    auto dfs = [&](auto&& self, int cur, int parent) -> void {
        dp[cur] = w[cur];
        for (auto next : edges[cur]) {
            if (next == parent) {
                continue;
            }
            self(self, next, cur);
            dp[cur] += dp[next];
        }
        if (dp[cur] > c[cur]) {
            bad++;
        }
    };
    dfs(dfs, 0, -1);

    int ans = 0;
    if (bad == 0) {
        ans++;
    }

    auto dfs1 = [&](auto&& self, int cur, int parent) -> void {
        for (auto next : edges[cur]) {
            if (next == parent) {
                continue;
            }

            auto o_cur = dp[cur];
            auto o_next = dp[next];
            auto o_bad = bad;

            if (dp[cur] > c[cur]) {
                bad--;
            }
            if (dp[next] > c[next]) {
                bad--;
            }

            dp[next] = o_cur;
            dp[cur] = o_cur - o_next;

            if (dp[cur] > c[cur]) {
                bad++;
            }
            if (dp[next] > c[next]) {
                bad++;
            }
            if (bad == 0) {
                ans++;
            }
            self(self, next, cur);

            // 回溯
            dp[cur] = o_cur;
            dp[next] = o_next;
            bad = o_bad;
        }
    };
    dfs1(dfs1, 0, -1);

    cout << ans << "\n";
}