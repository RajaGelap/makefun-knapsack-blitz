import os
import sys

_SC = {}


def _swar_cap(items, W, mv):
    B = mv.bit_length()
    S = B + 1
    if W <= 64:
        full = _SC.get(B)
        if full is None:
            full = _SC[B] = ((1 << (65 * S)) - 1) // ((1 << S) - 1)
        ones = full >> ((64 - W) * S)
    else:
        ones = ((1 << ((W + 1) * S)) - 1) // ((1 << S) - 1)
    msb = ones << B
    w0, v0 = items[0]
    D = v0 * (ones >> (w0 * S))
    for w, v in items[1:]:
        sh = w * S
        cand = (D >> sh) + v * (ones >> sh)
        ge = ((D | msb) - cand) & msb
        D = cand ^ ((D ^ cand) & (ge - (ge >> B)))
    return D & ((1 << B) - 1)


def _swar_val(items, W, mv):
    B = (W + 1).bit_length()
    S = B + 1
    ones = ((1 << ((mv + 1) * S)) - 1) // ((1 << S) - 1)
    msb = ones << B
    D = (W + 1) << (mv * S)
    for w, v in items:
        if v <= mv:
            sh = v * S
            sub = ((D >> sh) | msb) - w * (ones >> sh)
            ok = sub & msb
            cand = sub & (ok - (ok >> B))
            ge = ((D | msb) - cand) & msb
            D = cand ^ ((D ^ cand) & (ge - (ge >> B)))
    return mv - (((D & -D).bit_length() - 1) // S)


def _mitm(items, W, tv):
    S = tv.bit_length() or 1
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
    mrv = -(tv + 1)
    for x in R:
        if x & bit_L:
            c = mrv + (x & mask)
            if c > best:
                best = c
        else:
            v = x & mask
            if v > mrv:
                mrv = v
    return best


def _solve(keyed, W):
    n = len(keyed)
    if n <= 2:
        return keyed[0][2] if n == 1 or keyed[0][2] >= keyed[1][2] else keyed[1][2]
    keyed.sort()
    wb = vb = s = 0
    for _, w, v in keyed:
        if wb + w <= W:
            wb += w
            vb += v
            s += 1
        else:
            break
    if s == n:
        return vb
    _, ws_b, vs_b = keyed[s]
    L = vb
    rem = W - wb
    for _, wi, vi in keyed[s + 1:]:
        if wi <= rem:
            rem -= wi
            L += vi
            if not rem:
                break
    Z = vs_b * W
    ds = []
    for _, w, v in keyed:
        if v > L:
            L = v
        d = v * ws_b - vs_b * w
        ds.append(d)
        if d > 0:
            Z += d
    U = Z // ws_b
    if L >= U:
        return L
    th = Z - (L + 1) * ws_b
    fw = fv = 0
    core = []
    for d, (_, w, v) in zip(ds, keyed):
        if d > th:
            fw += w
            fv += v
        elif -d <= th:
            core.append((w, v))
    rw = W - fw
    if rw < 0:
        return L
    if fv > L:
        L = fv
    if L >= U or rw == 0:
        return L
    core = [(w, v) for w, v in core if w <= rw]
    if not core:
        return L
    cw = sum(w for w, _ in core)
    cv = sum(v for _, v in core)
    if cw <= rw:
        return fv + cv if fv + cv > L else L
    uc = U - fv
    mv = cv if cv < uc else uc
    m = len(core)
    cb = m * (rw + 1) * (mv.bit_length() + 1)
    vb_ = m * (mv + 1) * ((rw + 1).bit_length() + 1)
    if m <= 30 and (1 << ((m + 1) >> 1)) * 1200 < (cb if cb < vb_ else vb_):
        r = _mitm(core, rw, cv)
    elif vb_ < cb:
        r = _swar_val(core, rw, mv)
    else:
        r = _swar_cap(core, rw, mv)
    return fv + r if fv + r > L else L


def main():
    if len(sys.argv) == 3:
        in_p, out_p = sys.argv[1], sys.argv[2]
    else:
        nm = next(x for x in os.listdir("/input") if x.endswith(".in"))
        in_p, out_p = "/input/" + nm, "/output/" + nm[:-3] + ".out"
    toks = open(in_p, "rb").read().split()
    T = int(toks[0])
    idx = 1
    out = ["0"] * T
    swar_cap = _swar_cap
    solve = _solve
    for t in range(T):
        N = int(toks[idx])
        wtok = toks[idx + 1]
        W = int(wtok)
        idx += 2
        end = idx + 2 * N
        if not N or W <= 0:
            idx = end
            continue
        if N <= 16 and W <= 64:
            items = []
            tw = tv = 0
            for p in range(idx, end, 2):
                w = int(toks[p])
                if w <= W:
                    v = int(toks[p + 1])
                    if v:
                        items.append((w, v))
                        tw += w
                        tv += v
            idx = end
            if items:
                out[t] = str(tv if tw <= W else swar_cap(items, W, tv))
            continue
        if W >= N * 1000000000000:
            # spec guarantees 1 <= weight <= 10^12
            out[t] = str(sum(map(int, toks[idx + 1:end:2])))
            idx = end
            continue
        if W <= 128 and N > 256:
            bks = [[] for _ in range(W + 1)]
            for w, v in zip(map(int, toks[idx:end:2]), map(int, toks[idx + 1:end:2])):
                if w <= W and v:
                    bks[w].append(v)
            idx = end
            keyed = []
            for w in range(1, W + 1):
                b = bks[w]
                if b:
                    cap = W // w
                    if len(b) > cap:
                        b.sort(reverse=True)
                        b = b[:cap]
                    keyed.extend((-v / w, w, v) for v in b)
            if keyed:
                out[t] = str(solve(keyed, W))
            continue
        if N >= 1000 and len(wtok) <= 10:
            lw = len(wtok)
            keyed = []
            tw = tv = 0
            for wt, vt in zip(toks[idx:end:2], toks[idx + 1:end:2]):
                l = len(wt)
                if (l < lw or (l == lw and wt <= wtok)) and vt != b"0":
                    w = int(wt)
                    v = int(vt)
                    keyed.append((-v / w, w, v))
                    tw += w
                    tv += v
            idx = end
            if keyed:
                out[t] = str(tv if tw <= W else solve(keyed, W))
            continue
        ws = list(map(int, toks[idx:end:2]))
        iv = idx + 1
        idx = end
        if sum(ws) <= W:
            out[t] = str(sum(map(int, toks[iv:end:2])))
            continue
        keyed = []
        tw = tv = 0
        for w, v in zip(ws, map(int, toks[iv:end:2])):
            if w <= W and v:
                keyed.append((-v / w, w, v))
                tw += w
                tv += v
        if keyed:
            out[t] = str(tv if tw <= W else solve(keyed, W))
    with open(out_p, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
    os._exit(0)
