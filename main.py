import os
import sys

_SWAR_CACHE: dict[tuple[int, int], tuple[int, int]] = {}


def _resolve_paths() -> tuple[str, str]:
    if len(sys.argv) == 3:
        return sys.argv[1], sys.argv[2]
    for name in os.listdir("/input"):
        if name.endswith(".in"):
            return f"/input/{name}", f"/output/{name[:-3]}.out"
    raise FileNotFoundError("No .in file found in /input")


def _swar_cap(items: list[tuple[int, int]], W: int, max_val: int) -> int:
    if max_val <= 0:
        return 0
    B = max_val.bit_length()
    S = B + 1
    if W <= 64:
        key = (W, B)
        cached = _SWAR_CACHE.get(key)
        if cached is None:
            ones = ((1 << ((W + 1) * S)) - 1) // ((1 << S) - 1)
            msb = ones << B
            _SWAR_CACHE[key] = (ones, msb)
        else:
            ones, msb = cached
    else:
        ones = ((1 << ((W + 1) * S)) - 1) // ((1 << S) - 1)
        msb = ones << B
    D = 0
    for w, v in items:
        sh = w * S
        cand = (D >> sh) + v * (ones >> sh)
        ge = ((D | msb) - cand) & msb
        D = cand ^ ((D ^ cand) & (ge - (ge >> B)))
    return D & ((1 << B) - 1)


def _swar_val(items: list[tuple[int, int]], W: int, max_val: int) -> int:
    if max_val <= 0:
        return 0
    B = (W + 1).bit_length()
    S = B + 1
    ones = ((1 << ((max_val + 1) * S)) - 1) // ((1 << S) - 1)
    msb = ones << B
    D = (W + 1) << (max_val * S)
    for w, v in items:
        if v > max_val:
            continue
        sh = v * S
        sub = ((D >> sh) | msb) - w * (ones >> sh)
        ok = sub & msb
        cand = sub & (ok - (ok >> B))
        ge = ((D | msb) - cand) & msb
        D = cand ^ ((D ^ cand) & (ge - (ge >> B)))
    return max_val - (((D & -D).bit_length() - 1) // S)


def _mitm(items: list[tuple[int, int]], W: int, total_v: int) -> int:
    S = total_v.bit_length() or 1
    sh = S + 1
    mask = (1 << S) - 1
    bit_L = 1 << S
    mid = len(items) >> 1

    R = [0]
    for w, v in items[:mid]:
        p = (w << sh) | v
        R.extend(list(map(p.__add__, R)))
        R.sort()

    L = [(W << sh) | bit_L]
    for w, v in items[mid:]:
        d = v - (w << sh)
        L.extend(list(map(d.__add__, L)))
        L.sort()

    R.extend(L)
    R.sort()

    best = 0
    max_rv = -(total_v + 1)
    for x in R:
        if x & bit_L:
            cand = max_rv + (x & mask)
            if cand > best:
                best = cand
        else:
            v = x & mask
            if v > max_rv:
                max_rv = v
    return best


def _dispatch(items: list[tuple[int, int]], W: int, total_v: int, max_v: int) -> int:
    n = len(items)
    if n == 1:
        return items[0][1]
    if n == 2:
        v0, v1 = items[0][1], items[1][1]
        return v0 if v0 >= v1 else v1
    if n == 3:
        (w0, v0), (w1, v1), (w2, v2) = items
        b = v0 if v0 >= v1 else v1
        if v2 > b:
            b = v2
        if w0 + w1 <= W and v0 + v1 > b:
            b = v0 + v1
        if w0 + w2 <= W and v0 + v2 > b:
            b = v0 + v2
        if w1 + w2 <= W and v1 + v2 > b:
            b = v1 + v2
        return b

    cap_bits = n * (W + 1) * (max_v.bit_length() + 1)
    val_bits = n * (max_v + 1) * ((W + 1).bit_length() + 1)
    if n <= 30:
        mitm_cost = (1 << ((n + 1) >> 1)) * 1200
        if mitm_cost < cap_bits and mitm_cost < val_bits:
            return _mitm(items, W, total_v)
    if val_bits < cap_bits:
        return _swar_val(items, W, max_v)
    return _swar_cap(items, W, max_v)


def _solve(items: list[tuple[int, int]], W: int, total_w: int, total_v: int) -> int:
    if total_w <= W:
        return total_v
    n = len(items)
    if n <= 3 or (n <= 16 and W <= 64):
        if n <= 3:
            return _dispatch(items, W, total_v, total_v)
        return _swar_cap(items, W, total_v)
    if n <= 10:
        return _dispatch(items, W, total_v, total_v)

    keyed = [(-v / w, w, v) for w, v in items]
    keyed.sort()
    w_bar = 0
    v_bar = 0
    s = 0
    while s < n:
        _, w, v = keyed[s]
        if w_bar + w <= W:
            w_bar += w
            v_bar += v
            s += 1
        else:
            break
    if s == n:
        return v_bar

    _, ws_b, vs_b = keyed[s]
    c = W - w_bar

    # Feasible lower bound L: greedy fill from s+1 plus 1-swap around break item s
    L = v_bar
    rem = c
    for i in range(s + 1, n):
        _, wi, vi = keyed[i]
        if wi <= rem:
            rem -= wi
            L += vi
            if rem == 0:
                break
    need = ws_b - c
    lo_k = s - 6 if s > 6 else 0
    hi_i = s + 20 if s + 20 < n else n
    for k in range(lo_k, s):
        _, wk, vk = keyed[k]
        if wk >= need:
            rem2 = wk - need
            cand = v_bar - vk + vs_b
            for i in range(s + 1, hi_i):
                _, wi, vi = keyed[i]
                if wi <= rem2:
                    rem2 -= wi
                    cand += vi
            if cand > L:
                L = cand

    # Exact integer Lagrangian upper bound immune to float ratio ties
    Z_num = vs_b * W
    ds = [0] * n
    for i, (_, w, v) in enumerate(keyed):
        if v > L:
            L = v
        d = v * ws_b - vs_b * w
        ds[i] = d
        if d > 0:
            Z_num += d
    U_LP = Z_num // ws_b
    if L >= U_LP:
        return L

    thresh = Z_num - (L + 1) * ws_b
    fixed_w = 0
    fixed_v = 0
    core: list[tuple[int, int]] = []
    core_w = 0
    core_v = 0
    for d, (_, w, v) in zip(ds, keyed):
        if d > thresh:
            fixed_w += w
            fixed_v += v
        elif -d <= thresh:
            core.append((w, v))
            core_w += w
            core_v += v

    rem_W = W - fixed_w
    if rem_W < 0:
        return L
    if not core or rem_W == 0:
        return fixed_v if fixed_v > L else L
    if core_w > rem_W:
        ncore: list[tuple[int, int]] = []
        cw = 0
        cv = 0
        for w, v in core:
            if w <= rem_W:
                ncore.append((w, v))
                cw += w
                cv += v
        core, core_w, core_v = ncore, cw, cv
    if not core:
        return fixed_v if fixed_v > L else L
    if core_w <= rem_W:
        ans = fixed_v + core_v
        return ans if ans > L else L

    U_core = U_LP - fixed_v
    if U_core <= L - fixed_v:
        return L
    max_v = core_v if core_v < U_core else U_core
    ans = fixed_v + _dispatch(core, rem_W, core_v, max_v)
    return ans if ans > L else L


def main() -> None:
    in_path, out_path = _resolve_paths()
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    T = nums[0]
    idx = 1
    out = ["0"] * T
    solve = _solve
    swar_cap = _swar_cap

    for t in range(T):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if N == 0 or W <= 0:
            idx += 2 * N
            continue
        end = idx + 2 * N
        if N <= 16 and W <= 64:
            items: list[tuple[int, int]] = []
            tw = 0
            tv = 0
            for p in range(idx, end, 2):
                w = nums[p]
                v = nums[p + 1]
                if w <= W and v:
                    items.append((w, v))
                    tw += w
                    tv += v
            idx = end
            if not items:
                continue
            if tw <= W:
                out[t] = str(tv)
                continue
            n = len(items)
            if n == 1:
                out[t] = str(items[0][1])
            elif n == 2:
                v0, v1 = items[0][1], items[1][1]
                out[t] = str(v0 if v0 >= v1 else v1)
            else:
                out[t] = str(swar_cap(items, W, tv))
            continue

        ws = nums[idx:end:2]
        vs = nums[idx + 1:end:2]
        idx = end
        sum_w = sum(ws)
        if sum_w <= W:
            out[t] = str(sum(vs))
            continue

        if W <= 128 and N > 256:
            buckets: list[list[int]] = [[] for _ in range(W + 1)]
            for w, v in zip(ws, vs):
                if w <= W and v:
                    buckets[w].append(v)
            items = []
            tw = 0
            tv = 0
            for w in range(1, W + 1):
                b = buckets[w]
                if b:
                    cap = W // w
                    if len(b) > cap:
                        b.sort(reverse=True)
                        b = b[:cap]
                    for v in b:
                        items.append((w, v))
                        tw += w
                        tv += v
            if items:
                out[t] = str(solve(items, W, tw, tv))
            continue

        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
        if len(items) == N:
            out[t] = str(solve(items, W, sum_w, sum(vs)))
        elif items:
            tw, tv = map(sum, zip(*items))
            out[t] = str(solve(items, W, tw, tv))

    data = ("\n".join(out) + "\n").encode("ascii")
    try:
        with open(out_path, "wb") as f:
            f.write(data)
    except FileNotFoundError:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
