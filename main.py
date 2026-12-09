import os
from bisect import bisect_right

# Exact 0/1 knapsack solver. Reads the batch from /input/<id>.in and writes
# answers to /output/<id>.out. Standard input is closed, standard output is
# not read, so everything goes through those files. Python 3.13, stdlib only.
#
# Dispatch per case, cheapest exact method first:
#   (a) every usable item fits -> sum of values
#   (b) n <= 30 and both DPs are big -> meet in the middle
#   (c) n * W small -> DP over capacity, C-speed map(max) loops
#   (d) n * sumV small -> DP over values, C-speed map(min) loops
#   (e) otherwise -> Pareto frontier of nondominated (weight, value) pairs
# Items heavier than W or worth 0 are dropped first; they can never raise
# the answer. No dominance filter: in 0/1 knapsack a lighter, more valuable
# item does not make a heavier, cheaper one useless, the optimum can use both.


def dp_cap(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W:
            continue
        # dp[w:] = max(dp[w:], dp[:-w] + v), elementwise in C via map.
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp[:W + 1 - w])))
    return dp[W]


def dp_val(items, W, sumV):
    inf = 1 << 62
    dp = [inf] * (sumV + 1)
    dp[0] = 0
    for w, v in items:
        if v == 0:
            continue
        # dp[v:] = min(dp[v:], dp[:-v] + w), elementwise in C via map.
        dp[v:] = list(map(min, dp[v:], map(w.__add__, dp[:sumV + 1 - v])))
    for v in range(sumV, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def mitm(items, W):
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(sw + w, sv + v) for sw, sv in res if sw + w <= W]
        return res

    # Right half: sort by weight, keep only the best value so far, so the
    # value list is nondecreasing and bisect finds the best partner.
    r = subsets(right)
    r.sort()
    rw = []
    rv = []
    best = -1
    for w, v in r:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in subsets(left):
        i = bisect_right(rw, W - w) - 1
        if i >= 0 and v + rv[i] > ans:
            ans = v + rv[i]
    return ans


def pareto(items, W):
    front = [(0, 0)]
    for w, v in items:
        cand = [(fw + w, fv + v) for fw, fv in front if fw + w <= W]
        merged = front + cand
        merged.sort(key=lambda p: (p[0], -p[1]))
        new = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                new.append((fw, fv))
                best = fv
        front = new
    return front[-1][1] if front else 0


def solve_case(raw, W):
    tot_w = 0
    tot_v = 0
    items = []
    for w, v in raw:
        if w <= W and v > 0:
            items.append((w, v))
            tot_w += w
            tot_v += v
    if not items:
        return 0
    if tot_w <= W:
        return tot_v
    n = len(items)
    sumV = 0
    for _, v in items:
        sumV += v
    costW = n * (W + 1)
    costV = n * (sumV + 1)
    if n <= 30 and min(costW, costV) > 60000:
        return mitm(items, W)
    if costW <= costV:
        return dp_cap(items, W)
    if costV <= 2000000:
        return dp_val(items, W, sumV)
    return pareto(items, W)


def main():
    names = os.listdir("/input")
    name = names[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open("/input/" + name, "rb") as f:
        data = f.read().split()
    it = iter(map(int, data))
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        raw = []
        for _ in range(n):
            w = next(it)
            v = next(it)
            raw.append((w, v))
        out.append(str(solve_case(raw, W)))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
