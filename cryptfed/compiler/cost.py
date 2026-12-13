"""Relative cost model for CKKS graphs.

An operation on a ciphertext with L remaining RNS limbs in ring dimension N costs
about  w_op * L * (N / 16384) * (log2 N / 14).  The weights are milliseconds per
limb at N = 16384, measured with OpenFHE 1.5.1 on 8 threads; only their ratios
matter for choosing between graphs. Relinearisations are counted the way the
runtime performs them (lazily), and a slot sum is log2(slots) rotations.

On the trust-weighted FedAvg benchmark this kind of model ranked 29 compiled
variants with Spearman 0.81 against measured times and picked the fastest one.
"""
import math

WEIGHTS = dict(ctct=0.21, relin=2.3, ptct=0.08, add=0.13, rot=2.7,
               # interactive refresh of one ciphertext (threshold CKKS) with 3
               # key holders, on the context's full limbs, as CrypTFed runs it
               # (the key holders one after the other): 0.115 s at N = 2^15 and
               # 9 limbs, 0.47 s at N = 2^16 and 25 limbs
               refresh=5.0)
#: fixed cost of one refresh round (a round trip with the key holders), ms
REFRESH_ROUND_MS = 50.0
#: key shares the refresh weight was measured with; a refresh's cost grows
#: with the number of shares (one masked share each, see ThresholdChannel)
REFRESH_BASE_SHARES = 3


def op_cost(op, ring_dim, limbs):
    return WEIGHTS[op] * max(1, limbs) * (ring_dim / 16384) * (math.log2(ring_dim) / 14)


def predict(G, roots, ring_dim, model_size, context_depth=None, refresh_shares=REFRESH_BASE_SHARES):
    """Predicted relative cost (about milliseconds) of evaluating `roots`.

    context_depth: the depth of the context the graph runs in (default: the
    graph's own depth), which sets how many limbs every operation works on.
    """
    roots = roots if isinstance(roots, tuple) else (roots,)
    D = max(G.depth(r) for r in roots) if context_depth is None else context_depth
    slots = ring_dim // 2
    chunks = max(1, math.ceil(model_size / slots))
    users = G.users(roots)
    total, pending = 0.0, set()
    for n in G.topo(roots):
        if not G.enc(n):
            continue
        op, args, attr = G.nodes[n]
        k = chunks if G.shape(n) == 'vec' else 1
        level_in = max((G.depth(a) for a in args if G.enc(a)), default=0)
        limbs = D + 1 - level_in
        if op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                total += k * op_cost('ctct', ring_dim, limbs)
                pending.add(n)
            elif abs(G.cval(a if G.is_const(a) else b)) != 1.0:
                total += k * op_cost('ptct', ring_dim, limbs)
                if any(x in pending for x in args):
                    pending.add(n)
        elif op in ('add', 'neg'):
            total += k * op_cost('add', ring_dim, limbs)
            if any(x in pending for x in args):
                pending.add(n)
        elif op == 'barrier':
            if args[0] in pending:
                pending.add(n)
        elif op == 'refresh':
            total += k * op_cost('refresh', ring_dim, D + 1) * refresh_shares / REFRESH_BASE_SHARES
        elif op == 'pack':
            m = sum(1 for a in args if G.enc(a))
            total += m * (op_cost('ptct', ring_dim, limbs) + op_cost('add', ring_dim, limbs))
            if any(x in pending for x in args):
                total += m * op_cost('relin', ring_dim, limbs)
        elif op == 'extract':
            total += op_cost('ptct', ring_dim, limbs) + math.log2(slots) * op_cost('rot', ring_dim, limbs)
        elif op == 'sumslots':
            kin = chunks if G.shape(args[0]) == 'vec' else 1
            total += (kin - 1) * op_cost('add', ring_dim, limbs)
            total += math.log2(slots) * op_cost('rot', ring_dim, limbs)
        elif op == 'cheb':
            deg = len(attr[0]) - 1
            products = math.ceil(math.sqrt(2 * deg)) + math.ceil(math.log2(deg + 1))
            total += k * products * (op_cost('ctct', ring_dim, limbs) + op_cost('relin', ring_dim, limbs))
    for n in pending:
        k = chunks if G.shape(n) == 'vec' else 1
        needs = n in roots or any(
            (G.op(u) == 'mul' and all(G.enc(a) for a in G.args(u))) or G.op(u) in ('sumslots', 'cheb', 'refresh')
            for u in users.get(n, []))
        if needs:
            total += k * op_cost('relin', ring_dim, D + 1 - G.depth(n))
    if any(G.op(n) == 'refresh' for n in G.topo(roots)):
        from .ir import refresh_layers
        total += REFRESH_ROUND_MS * max(refresh_layers(G, roots).values())
    return total
