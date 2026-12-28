"""Exact minimum set cover, least CPU.

Reads one batch of instances from the only .in file in MAKEFUN_INPUT_DIR
(or /input; standard input when neither exists) and writes one integer per
instance to <id>.out in MAKEFUN_OUTPUT_DIR (or /output; standard output
otherwise): the fewest subsets covering {0..U-1}, or -1 when some element
is in no subset.

Method: bitmask iterative deepening. Subsets are Python ints (U <= 40),
so covering is a few integer ops. Duplicate and dominated subsets are
dropped, then a lower bound is taken (the best of three cheap bounds) and
a depth-first search tries covers of that many subsets, then one more,
and so on, branching on the uncovered element in the fewest subsets and
remembering failed (uncovered, depth) states. The first k that works is
the minimum, so every answer is exact.
"""

import os
import sys

sys.setrecursionlimit(10000)


def _read_input():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if len(names) == 1:
        with open(os.path.join(in_dir, names[0]), "rb") as f:
            return f.read(), names[0][:-3]
    return sys.stdin.buffer.read(), None


def _write_output(data, stem):
    if stem is None:
        sys.stdout.buffer.write(data)
        return
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "wb") as f:
        f.write(data)


def _solve_instance(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop empty subsets, dedupe, then drop any subset contained in
    # another: replacing it by the larger one never hurts a cover, so the
    # minimum count is unchanged. Largest first, so a kept subset is
    # never dominated by one seen later.
    uniq = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    kept = []
    for m in uniq:
        if any((m & n) == m for n in kept):
            continue
        kept.append(m)
    masks = kept
    if masks[0] == full:
        return 1
    sizes = [m.bit_count() for m in masks]
    max_size = sizes[0]
    by_elem = [[] for _ in range(U)]
    conflict = [0] * U
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            by_elem[e].append(m)
            conflict[e] |= m
            mm ^= lsb
    # Lower bound 1: the universe over the largest subset, rounded up.
    lb = -(-U // max_size)
    # Lower bound 2: the fewest of the largest subsets whose sizes add
    # up to the universe; any cover of t subsets covers at most that sum.
    total = 0
    for t, s in enumerate(sizes, 1):
        total += s
        if total >= U:
            if t > lb:
                lb = t
            break
    # Lower bound 3: a packing, a set of elements no two of which share
    # a subset; each needs its own subset. Greedy, taking each time the
    # remaining element blocked by the fewest others.
    remaining = full
    packing = 0
    while remaining:
        best_e = -1
        best_c = None
        rr = remaining
        while rr:
            lsb = rr & -rr
            e = lsb.bit_length() - 1
            c = (conflict[e] & remaining).bit_count()
            if best_c is None or c < best_c:
                best_e, best_c = e, c
                if c <= 1:
                    break
            rr ^= lsb
        packing += 1
        remaining &= ~conflict[best_e]
    if packing > lb:
        lb = packing
    # Upper bound: the greedy cover, the subset holding the most elements
    # not yet covered, again and again.
    uncovered = full
    ub = 0
    while uncovered:
        best_m = 0
        best_c = -1
        for m in masks:
            c = (m & uncovered).bit_count()
            if c > best_c:
                best_c, best_m = c, m
        uncovered &= ~best_m
        ub += 1
    if lb == ub:
        return lb
    # Branch on the uncovered element in the fewest subsets. Candidates
    # are tried largest first: at the root that is exactly the order by
    # coverage, and deeper it stays a good proxy without re-sorting at
    # every node. The memo maps an uncovered set to the largest depth
    # that failed on it: failing with d subsets also fails with fewer,
    # so the failed rounds of iterative deepening prune the later ones.
    order = sorted(range(U), key=lambda e: len(by_elem[e]))
    for e in range(U):
        by_elem[e].sort(key=int.bit_count, reverse=True)
    memo = {}

    def dfs(uncovered, d):
        if uncovered == 0:
            return True
        if d == 0:
            return False
        if uncovered.bit_count() > d * max_size:
            return False
        if memo.get(uncovered, -1) >= d:
            return False
        for e in order:
            if (uncovered >> e) & 1:
                break
        for m in by_elem[e]:
            if dfs(uncovered & ~m, d - 1):
                return True
        if d > memo.get(uncovered, -1):
            memo[uncovered] = d
        return False

    for k in range(lb, ub):
        if dfs(full, k):
            return k
    return ub


def main():
    data, stem = _read_input()
    nums = list(map(int, data.split()))
    if not nums:
        _write_output(b"", stem)
        return
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        U, M = nums[pos], nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for _ in range(k):
                m |= 1 << nums[pos]
                pos += 1
            masks.append(m)
        out.append(str(_solve_instance(U, masks)))
    _write_output(("\n".join(out) + "\n").encode(), stem)


if __name__ == "__main__":
    main()
