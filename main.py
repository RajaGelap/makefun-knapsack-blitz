from heapq import nlargest
from itertools import repeat
from math import gcd
from operator import add
import os
import sys


def _resolve_paths() -> tuple[str, str]:
    if len(sys.argv) == 3:
        return sys.argv[1], sys.argv[2]
    for name in os.listdir("/input"):
        if name.endswith(".in"):
            return f"/input/{name}", f"/output/{name[:-3]}.out"
    raise FileNotFoundError("No .in file found in /input")


def _sort_ratio_exact(items: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # Sort descending by v/w, then repair any float-precision inversions by exact cross-multiplication
    items.sort(key=lambda x: x[1] / x[0], reverse=True)
    n = len(items)
    swapped = True
    while swapped:
        swapped = False
        for i in range(n - 1):
            w0, v0 = items[i]
            w1, v1 = items[i + 1]
            if v0 * w1 < v1 * w0:
                items[i], items[i + 1] = items[i + 1], items[i]
                swapped = True
    return items


def _bnb_try(items: list[tuple[int, int]], W: int, node_budget: int) -> int:
    # Exact integer Dantzig LP upper-bound Branch-and-Bound; returns >= 0 if proven optimal, else -1
    ordered = _sort_ratio_exact(items)
    n = len(ordered)
    ws = [0] * n
    vs = [0] * n
    for i, (w, v) in enumerate(ordered):
        ws[i] = w
        vs[i] = v

    # Greedy lower bound (also single best item); exact only if all taken items are a contiguous prefix
    best = 0
    rem = W
    prefix_exact = True
    for i in range(n):
        wi = ws[i]
        vi = vs[i]
        if wi <= rem:
            rem -= wi
            best += vi
            if rem == 0 and prefix_exact:
                return best
        else:
            prefix_exact = False
        if vi > best:
            best = vi

    # Root LP upper bound check
    rem = W
    lp_val = 0
    for i in range(n):
        wi = ws[i]
        if wi <= rem:
            rem -= wi
            lp_val += vs[i]
        else:
            lp_val += (rem * vs[i]) // wi
            break
    if best >= lp_val:
        return best

    suf_v = [0] * (n + 1)
    acc = 0
    for i in range(n - 1, -1, -1):
        acc += vs[i]
        suf_v[i] = acc

    nodes = 0
    aborted = False

    def dfs(idx: int, rem_w: int, cur_v: int) -> None:
        nonlocal best, nodes, aborted
        if aborted or rem_w <= 0 or idx >= n:
            if cur_v > best:
                best = cur_v
            return
        if cur_v + suf_v[idx] <= best:
            return
        nodes += 1
        if nodes > node_budget:
            aborted = True
            return

        # Compute exact Dantzig integer upper bound from idx onward
        r = rem_w
        ub = cur_v
        j = idx
        while j < n:
            wj = ws[j]
            if wj <= r:
                r -= wj
                ub += vs[j]
                j += 1
            else:
                ub += (r * vs[j]) // wj
                break
        if ub <= best:
            return
        if j == n:
            if ub > best:
                best = ub
            return
        if r == 0:
            if ub > best:
                best = ub
            return

        wi = ws[idx]
        vi = vs[idx]
        if wi <= rem_w:
            if cur_v + vi > best:
                best = cur_v + vi
            dfs(idx + 1, rem_w - wi, cur_v + vi)
            if aborted:
                return
        dfs(idx + 1, rem_w, cur_v)

    dfs(0, W, 0)
    return -1 if aborted else best


def _dp_value(items: list[tuple[int, int]], W: int) -> int:
    dp = [0]
    add_fn = add
    min_fn = min
    repeat_fn = repeat
    items.sort(key=lambda x: x[1])
    for w, v in items:
        old_len = len(dp)
        limit = old_len
        while limit > 0 and dp[limit - 1] + w > W:
            limit -= 1
        if limit <= 0:
            continue
        new_len = limit + v
        if new_len > old_len:
            dp.extend([W + 1] * (new_len - old_len))
        if limit == old_len:
            dp[v:] = map(min_fn, dp[v:], map(add_fn, dp, repeat_fn(w, limit)))
        else:
            dp[v:new_len] = map(min_fn, dp[v:new_len], map(add_fn, dp[:limit], repeat_fn(w, limit)))
        while len(dp) > 1 and dp[-1] > W:
            dp.pop()
    return len(dp) - 1


def _dp_capacity(items: list[tuple[int, int]], W: int) -> int:
    if len(items) > 1:
        g = gcd(*(w for w, _ in items))
        if g > 1:
            W //= g
            items = [(w // g, v) for w, v in items]
    items.sort(key=lambda x: x[0])
    dp = [0]
    cur_cap = 0
    add_fn = add
    max_fn = max
    repeat_fn = repeat
    for w, v in items:
        new_cap = cur_cap + w
        if new_cap > W:
            new_cap = W
        if new_cap > cur_cap:
            dp.extend([dp[-1]] * (new_cap - cur_cap))
            cur_cap = new_cap
        src_len = cur_cap + 1 - w
        dp[w:] = map(max_fn, dp[w:], map(add_fn, dp[:src_len], repeat_fn(v, src_len)))
    return dp[-1]


def _pareto_subsets(items: list[tuple[int, int]], W: int) -> tuple[list[int], list[int]]:
    ws = [0]
    vs = [0]
    for iw, iv in items:
        n = len(ws)
        nws = [0] * (n * 2)
        nvs = [0] * (n * 2)
        i = 0
        j = 0
        k = 0
        max_v = -1
        while i < n and j < n:
            w1 = ws[i]
            w2 = ws[j] + iw
            if w1 < w2:
                v1 = vs[i]
                i += 1
                if v1 > max_v:
                    nws[k] = w1
                    nvs[k] = v1
                    max_v = v1
                    k += 1
            elif w2 < w1:
                if w2 <= W:
                    v2 = vs[j] + iv
                    j += 1
                    if v2 > max_v:
                        nws[k] = w2
                        nvs[k] = v2
                        max_v = v2
                        k += 1
                else:
                    j = n
            else:
                v1 = vs[i]
                i += 1
                v2 = vs[j] + iv
                j += 1
                v_best = v1 if v1 >= v2 else v2
                if v_best > max_v:
                    nws[k] = w1
                    nvs[k] = v_best
                    max_v = v_best
                    k += 1
        while i < n:
            v1 = vs[i]
            if v1 > max_v:
                nws[k] = ws[i]
                nvs[k] = v1
                max_v = v1
                k += 1
            i += 1
        while j < n:
            w2 = ws[j] + iw
            if w2 > W:
                break
            v2 = vs[j] + iv
            if v2 > max_v:
                nws[k] = w2
                nvs[k] = v2
                max_v = v2
                k += 1
            j += 1
        del nws[k:]
        del nvs[k:]
        ws = nws
        vs = nvs
    return ws, vs


def _mitm(items: list[tuple[int, int]], W: int) -> int:
    mid = len(items) >> 1
    lw, lv = _pareto_subsets(items[:mid], W)
    rw, rv = _pareto_subsets(items[mid:], W)
    best = 0
    j = len(rw) - 1
    for i, w in enumerate(lw):
        while j >= 0 and w + rw[j] > W:
            j -= 1
        if j < 0:
            break
        cand = lv[i] + rv[j]
        if cand > best:
            best = cand
    return best


def _solve_case(items: list[tuple[int, int]], W: int, total_w: int, total_v: int) -> int:
    n = len(items)
    if n == 0 or W <= 0:
        return 0
    if total_w <= W:
        return total_v
    if n == 1:
        return items[0][1]

    # Exact weight-bucket pruning when W is small
    if W <= 10000 and n > 64:
        buckets: dict[int, list[int]] = {}
        for w, v in items:
            lst = buckets.get(w)
            if lst is None:
                buckets[w] = [v]
            else:
                lst.append(v)
        pruned: list[tuple[int, int]] = []
        tw = 0
        tv = 0
        for w, lst in buckets.items():
            cap_cnt = W // w
            if len(lst) > cap_cnt:
                lst = nlargest(cap_cnt, lst)
            for v in lst:
                pruned.append((w, v))
                tw += w
                tv += v
        items = pruned
        n = len(items)
        total_w = tw
        total_v = tv
        if total_w <= W:
            return total_v

    # Exact value-bucket pruning when values are tiny
    if n > 64:
        max_v = max(v for _, v in items)
        if max_v <= 64:
            vbuckets: dict[int, list[int]] = {}
            for w, v in items:
                lst = vbuckets.get(v)
                if lst is None:
                    vbuckets[v] = [w]
                else:
                    lst.append(w)
            pruned_v: list[tuple[int, int]] = []
            tw = 0
            tv = 0
            for v, lst in vbuckets.items():
                lst.sort()
                acc = 0
                for w in lst:
                    acc += w
                    if acc > W:
                        break
                    pruned_v.append((w, v))
                    tw += w
                    tv += v
            items = pruned_v
            n = len(items)
            total_w = tw
            total_v = tv
            if total_w <= W:
                return total_v

    cap_work = n * W
    val_work = n * total_v
    # Try fast exact Branch-and-Bound before heavy DP/MITM on non-tiny cases
    if n > 8 and (cap_work > 5000 and val_work > 5000):
        bnb_ans = _bnb_try(items, W, 1500)
        if bnb_ans >= 0:
            return bnb_ans
    if n <= 30:
        mitm_work = 1 << ((n + 1) >> 1)
        if mitm_work <= cap_work and mitm_work <= val_work:
            return _mitm(items, W)
    if val_work <= cap_work:
        return _dp_value(items, W)
    return _dp_capacity(items, W)


def main() -> None:
    in_path, out_path = _resolve_paths()
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    T = nums[0]
    idx = 1
    out = ["0"] * T
    solve = _solve_case
    for t in range(T):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if N == 0 or W <= 0:
            idx += 2 * N
            continue
        end = idx + 2 * N
        ws = nums[idx:end:2]
        vs = nums[idx + 1:end:2]
        idx = end
        # Fast-path all-fit check in C-speed sum before building filtered item tuples
        if sum(ws) <= W:
            out[t] = str(sum(vs))
            continue
        items = [(w, v) for w, v in zip(ws, vs) if 0 < v and w <= W]
        if items:
            tw = 0
            tv = 0
            for w, v in items:
                tw += w
                tv += v
            out[t] = str(solve(items, W, tw, tv))
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
