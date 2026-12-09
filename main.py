import os
import sys


def _cap(items, W, mv):
    B = mv.bit_length()
    S = B + 1
    ones = ((1 << ((W + 1) * S)) - 1) // ((1 << S) - 1)
    msb = ones << B
    D = items[0][1] * (ones >> (items[0][0] * S))
    for w, v in items[1:]:
        d = (((D + v * ones) >> (w * S)) | msb) - D
        g = d & msb
        D += d & (g - (g >> B))
    return D & ((1 << B) - 1)


def _val(items, W, mv):
    B = (W + 1).bit_length()
    S = B + 1
    ones = ((1 << ((mv + 1) * S)) - 1) // ((1 << S) - 1)
    msb = ones << B
    D = (W + 1) << (mv * S)
    for w, v in items:
        if v <= mv:
            sub = ((D | msb) - w * ones) >> (v * S)
            ok = sub & msb
            c = sub & (ok - (ok >> B))
            d = (D | msb) - c
            g = d & msb
            D = c + (d & (g - (g >> B)))
    return mv - (((D & -D).bit_length() - 1) // S)


def _mitm(items, W, tv):
    S = tv.bit_length() or 1
    sh = S + 1
    mask = (1 << S) - 1
    bit = 1 << S
    mid = len(items) >> 1
    R = [0]
    for w, v in items[:mid]:
        R.extend(list(map(((w << sh) | v).__add__, R)))
        R.sort()
    L = [(W << sh) | bit]
    for w, v in items[mid:]:
        L.extend(list(map((v - (w << sh)).__add__, L)))
        L.sort()
    R.extend(L)
    R.sort()
    best, mrv = 0, -(tv + 1)
    for x in R:
        if x & bit:
            if (c := mrv + (x & mask)) > best:
                best = c
        elif (v := x & mask) > mrv:
            mrv = v
    return best


def _solve(a, W):
    n = len(a)
    if n <= 2:
        return a[0][2] if n == 1 or a[0][2] >= a[1][2] else a[1][2]
    a.sort()
    wb = vb = s = 0
    for _, w, v in a:
        if wb + w <= W:
            wb += w
            vb += v
            s += 1
        else:
            break
    if s == n or wb == W:
        return vb
    _, ws, vs = a[s]
    rem = W - wb
    L, r0, mv0 = vb, rem, vs
    Z = vs * W
    ds = []
    for i, (_, w, v) in enumerate(a):
        if i > s and w <= r0:
            r0 -= w
            L += v
        if v > mv0:
            mv0 = v
        d = v * ws - vs * w
        ds.append(d)
        if d > 0:
            Z += d
    if mv0 > L:
        L = mv0
    U = Z // ws
    if W <= 4500000:
        u0 = vb + (rem * a[s + 1][2]) // a[s + 1][1] if s + 1 < n else vb
        u1 = vb + vs - ((ws - rem) * a[s - 1][2] + a[s - 1][1] - 1) // a[s - 1][1] if s else vb
        if (u2 := u0 if u0 > u1 else u1) < U:
            U = u2
    if L >= U:
        return L
    th = Z - (L + 1) * ws
    fw = fv = 0
    core = []
    for d, (_, w, v) in zip(ds, a):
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
    if L >= U or not rw:
        return L
    cw = cv = 0
    c2 = []
    for w, v in core:
        if w <= rw:
            c2.append((w, v))
            cw += w
            cv += v
    if cw <= rw:
        return fv + cv if fv + cv > L else L
    mv = cv if cv < U - fv else U - fv
    m = len(c2)
    cb = m * (rw + 1) * (mv.bit_length() + 1)
    vb_ = m * (mv + 1) * ((rw + 1).bit_length() + 1)
    if m <= 30 and (1 << ((m + 1) >> 1)) * 1200 < (cb if cb < vb_ else vb_):
        r = _mitm(c2, rw, cv)
    elif vb_ < cb:
        r = _val(c2, rw, mv)
    else:
        r = _cap(c2, rw, mv)
    return fv + r if fv + r > L else L


def main():
    if len(sys.argv) == 3:
        in_p, out_p = sys.argv[1], sys.argv[2]
    else:
        nm = [x for x in os.listdir("/input") if x.endswith(".in")][0]
        in_p, out_p = "/input/" + nm, "/output/" + nm[:-3] + ".out"
    ob = getattr(os, "O_BINARY", 0)
    fd = os.open(in_p, os.O_RDONLY | ob)
    sz = os.fstat(fd).st_size
    data = os.read(fd, sz) if sz else b""
    while len(data) < sz:
        ch = os.read(fd, sz - len(data))
        if not ch:
            break
        data += ch
    os.close(fd)
    toks = data.split()
    T = int(toks[0])
    idx = 1
    out = ["0"] * T
    for t in range(T):
        N, W = int(toks[idx]), int(toks[idx + 1])
        idx += 2
        end = idx + 2 * N
        if not N or W <= 0:
            idx = end
            continue
        if W >= N * 1000000000000:
            out[t] = str(sum(map(int, toks[idx + 1:end:2])))
            idx = end
            continue
        ws = list(map(int, toks[idx:end:2]))
        iv = idx + 1
        idx = end
        if sum(ws) <= W:
            out[t] = str(sum(map(int, toks[iv:end:2])))
            continue
        vs = list(map(int, toks[iv:end:2]))
        if W <= 128 and N > 256:
            bks = [[] for _ in range(W + 1)]
            for w, v in zip(ws, vs):
                if w <= W and v:
                    bks[w].append(v)
            ws, vs = [], []
            for w in range(1, W + 1):
                if b := bks[w]:
                    cap = W // w
                    if len(b) > cap:
                        b.sort(reverse=True)
                        b = b[:cap]
                    ws.extend([w] * len(b))
                    vs.extend(b)
        a = []
        tw = tv = 0
        for w, v in zip(ws, vs):
            if w <= W and v:
                a.append((-v / w, w, v))
                tw += w
                tv += v
        if a:
            out[t] = str(tv if tw <= W else _solve(a, W))
    buf = ("\n".join(out) + "\n").encode()
    fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | ob, 0o644)
    while buf:
        buf = buf[os.write(fd, buf):]
    os.close(fd)


if __name__ == "__main__":
    main()
    os._exit(0)
