#!/usr/bin/env python3
"""Memory M1's host model (docs/plans/glm-memory.md section 2.11 O-CPU): the 32-row ring of indexer entries against
the [T][257] table, under the engine's control flow. Extends judge 1's ring_model.py (the design workflow's review)
with the position tags, the error record, split launches and missing carries.

The device (per slot, both arms side by side):
  - entries: step.cu indexer_entry writes rows [P, P + R) of a launch -- the table at row q, the ring at row q & 31
    with tag q (entry_ring.cu indexer_entry_ring);
  - pool keys: for every row whose position completes pool p (tokens % 4 == 0), pool_key_step reads table rows
    4p .. 4p + 3, pool_key_ring ring rows (4p & 31) + j and checks their tags (the first mismatch sets the record);
  - an entry's content is the prefix hash of the token sequence the launch computes with (the committed history
    below P, the launch's own tokens from P): a stale or rewritten entry differs from the truth.
The control: GlmSlot's (engine.cu) -- prefill commands as 16-row span launches with one-row remainders or as chunk
sub-spans of <= 16 rows (the last one shorter); verify launches of 2 .. 16 rows (the joint bank's 8 included) with
a random acceptance and a random share of the accepted rows the session takes (the rest leaves KDA-pending rows a
kOpTruncate cuts inside); snapshots after prefill commands with nothing pending, in a shared pool with SnapPool's
refresh, drop-after and LRU eviction; truncates (kOpTruncate inside the last verify's rows, else kOpRestore from the
latest entry at or below, then the replay of history[entry, n), else kOpReset and a full replay); resets; the batch
prefix copies (sample-runs: one prefix restored before every run of >= 64 positions; the joint test's two slots,
each restored, then advanced by joint steps of one 8-row bank per slot); two slots sharing the snapshot pool.

Every pool-key read checks, per row of the pool: the table's entry == the truth (the engine's own invariant: the
position-indexed caches are rewritten before they are read), and for the ring: a flag iff the entry is not the
truth. PASS iff, with the ring carried by every rewind: 0 table errors, 0 flags, every pool key == the table arm's,
restores observed at every residue mod 4, each more than 32 positions after its snapshot as well as within 32; and
the negative controls: without the carry every wrong read is flagged (none silent) and wrong reads occur after
restores at residues 1, 2 and 3 but never at residue 0; split launches (entries at P, P + 16, P + 32 before their
pool keys) are flagged; the deterministic residue scenarios trip exactly at residues 1, 2 and 3.

  entry_ring_model.py [--seeds N] [--ops N]      (defaults 60 x 4000, judge 1's)
Exit 0 and "entry_ring_model: PASS" only if every check passes.
"""
import argparse
import collections
import random
import sys

RING = 32
MASK = RING - 1
M64 = (1 << 64) - 1


def chain(h, tok):
    return hash((h, tok)) & M64


class Slot:
    """One slot's device state in both arms, and the counters of its pool-key reads."""

    def __init__(self, stats, carry=True):
        self.stats, self.carry = stats, carry
        self.seq, self.ph = [], [0]          # the device's committed tokens [0, dev) and their prefix hashes
        self.table = {}                       # the reference arm: position -> entry
        self.ring = [(-1, None)] * RING       # the candidate arm: (tag, entry)
        self.err = None                       # the error record: (want, got) of the first mismatch
        self.last_restore = None              # (residue, every ring row rewritten since the copy) of the last rewind

    @property
    def dev(self):
        return len(self.seq)

    def entries(self, P, toks):
        """indexer_entry over rows [P, P + R): the contents the launch computes (its sequence's prefix hashes)."""
        h = self.ph[P]
        out = []
        for r, t in enumerate(toks):
            h = chain(h, t)
            q = P + r
            self.table[q] = h
            self.ring[q & MASK] = (q, h)
            out.append(h)
        return out

    def pool_keys(self, P, toks, launch):
        """pool_key_step / pool_key_ring over the launch's rows; `launch` = the contents entries() wrote."""
        st = self.stats
        for r in range(len(toks)):
            t = P + 1 + r
            if t % 4:
                continue
            p = t // 4 - 1
            truth = [self.ph[q + 1] if q < P else launch[q - P] for q in range(4 * p, 4 * p + 4)]
            ref = [self.table.get(q) for q in range(4 * p, 4 * p + 4)]
            rows = [self.ring[((4 * p) & MASK) + j] for j in range(4)]
            st["pool_reads"] += 1
            if ref != truth:
                st["table_errors"] += 1
            bad_tags = [(4 * p + j, rows[j][0]) for j in range(4) if rows[j][0] != 4 * p + j]
            wrong = [rows[j][1] for j in range(4)] != truth
            if bad_tags:
                st["flags"] += 1
                if self.err is None:
                    self.err = bad_tags[0]
            if wrong:
                st["wrong_reads"] += 1
                if not bad_tags:
                    st["silent_wrong"] += 1
                if self.last_restore is not None:
                    st["wrong_by_residue"][self.last_restore[0]] += 1
            elif bad_tags:
                st["false_flags"] += 1
            if not wrong and not bad_tags and [rows[j][1] for j in range(4)] != ref:
                st["key_differs"] += 1

    def launch(self, P, toks, commit):
        """One entry launch and its pool-key launch at P == dev; then the committed rows: toks[:commit]."""
        assert P == self.dev, (P, self.dev)
        assert 1 <= len(toks) <= 16 and 1 <= commit <= len(toks)
        self.stats["launch_rows"][len(toks)] += 1
        written = self.entries(P, toks)
        self.pool_keys(P, toks, written)
        self.commit(toks[:commit])

    def commit(self, toks):
        for t in toks:
            self.ph.append(chain(self.ph[-1], t))
            self.seq.append(t)

    def cut(self, n):  # the device position goes back to n (the position-indexed caches stay)
        del self.seq[n:]
        del self.ph[n + 1:]

    def save(self):  # a ring copy (snap_copy / prefix_state_copy carry it)
        return list(self.ring)

    def restore(self, at, copy):
        """A rewind to `at` (kOpRestore, a batch prefix restore). Far: every ring row was rewritten since the copy."""
        far = sum(1 for i in range(RING) if self.ring[i] != copy[i]) == RING
        self.cut(at)
        if self.carry:
            self.ring = list(copy)
        self.stats["restores"][(at % 4, far)] += 1
        self.last_restore = (at % 4, far)


class Pool:
    """SnapPool's rules (slot_core.h) for what the model needs: an entry per (owner, position) holding a ring copy;
    refresh without a copy; drop_after / forget; LRU eviction of the K entries."""

    def __init__(self, k):
        self.k, self.e, self.clock = k, {}, 0   # (owner, pos) -> [ring copy, used]

    def snapshot(self, owner, pos, slot):
        self.clock += 1
        key = (owner, pos)
        if key in self.e:          # refresh: the entry already holds this position's state (no copy)
            self.e[key][1] = self.clock
            return
        if len(self.e) >= self.k:  # evict the least recently used
            del self.e[min(self.e, key=lambda x: self.e[x][1])]
        self.e[key] = [slot.save(), self.clock]

    def best(self, owner, n):
        c = [p for (o, p) in self.e if o == owner and p <= n]
        return max(c) if c else None

    def drop_after(self, owner, n):
        for key in [x for x in self.e if x[0] == owner and x[1] > n]:
            del self.e[key]

    def forget(self, owner):
        for key in [x for x in self.e if x[0] == owner]:
            del self.e[key]


class Driver:
    """GlmSlot-like control of one slot (engine.cu GlmSlot::run / truncate / reset_device)."""

    def __init__(self, rnd, slot, pool, owner, stats):
        self.rnd, self.s, self.pool, self.owner, self.st = rnd, slot, pool, owner, stats
        self.hist = []        # the session's history (what it fed)
        self.anchor = -1      # the last verify's anchor (kOpTruncate inside its rows)

    def tok(self):
        return self.rnd.randrange(50)

    def prefill(self, toks):
        """One prefill command: span launches (16 rows, the remainder one row at a time) or chunk sub-spans."""
        s, o = self.s, 0
        chunk = self.rnd.random() < 0.5
        self.st["prefill_paths"]["chunk" if chunk else "span"] += 1
        while o < len(toks):
            left = len(toks) - o
            R = min(16, left) if chunk else (16 if left >= 16 else 1)
            s.launch(s.dev, toks[o:o + R], R)
            o += R
        self.anchor = -1

    def run_prompt(self, toks, mark=True):
        self.hist.extend(toks)
        self.prefill(toks)
        if mark and self.rnd.random() < 0.6:  # a rollback point at the command's end: a snapshot (nothing pending)
            self.pool.snapshot(self.owner, self.s.dev, self.s)

    def sync(self):  # GlmSlot::run: rows the history never took are cut (kOpTruncate inside the last verify's rows)
        if len(self.hist) != self.s.dev:
            assert self.anchor >= 0 and self.anchor <= len(self.hist) <= self.s.dev
            self.s.cut(len(self.hist))
            self.st["kop_truncate"] += 1

    def verify(self, R=None, take_all=False):
        """One verify launch at P = dev: row 0 the pending feed (position P), rows 1 .. R - 1 drafts; k rows commit
        (the drafts that matched + 1). The session feeds the anchor, then takes some of the k - 1 rows the step
        computed ahead (GlmSlot's `ahead`, served without a forward): the rest stays KDA-pending until a kOpTruncate."""
        self.sync()
        s = self.s
        P = s.dev
        R = R or self.rnd.choice([2, 3, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16])
        toks = [self.tok() for _ in range(R)]
        k = self.rnd.randrange(1, R + 1)
        s.launch(P, toks, k)
        self.anchor = P
        took = k - 1 if take_all else self.rnd.randrange(0, k)
        self.hist.extend(toks[:1 + took])

    def truncate(self, n):  # GlmSlot::truncate(n)
        s = self.s
        del self.hist[n:]
        self.pool.drop_after(self.owner, n)
        if n == s.dev:
            return
        if self.anchor >= 0 and self.anchor <= n <= s.dev:
            s.cut(n)
            self.st["kop_truncate"] += 1
            return
        best = self.pool.best(self.owner, n)
        if best is None:
            self.reset(replay=True)
            return
        s.restore(best, self.pool.e[(self.owner, best)][0])
        self.anchor = -1
        self.prefill(self.hist[best:n])  # the session replays history[best, n)

    def reset(self, replay):
        s = self.s
        s.cut(0)
        self.pool.forget(self.owner)
        self.anchor = -1
        s.last_restore = None
        self.st["resets"] += 1
        if replay and self.hist:  # the lost-state path: the whole kept history again
            self.prefill(list(self.hist))
        else:
            self.hist = []

    def step(self):
        x = self.rnd.random()
        if x < 0.25:
            n = self.rnd.randrange(1, 70) if self.rnd.random() < 0.9 else self.rnd.randrange(70, 400)
            self.sync()
            self.run_prompt([self.tok() for _ in range(n)])
        elif x < 0.70:
            self.verify()
        elif x < 0.92:  # a new request's kept prefix (the session's truncate; GlmSlot::truncate, no sync first)
            h = len(self.hist)
            n = self.rnd.randrange(0, h + 1) if self.rnd.random() < 0.3 else self.rnd.randrange(max(0, h - 40), h + 1)
            self.truncate(n)
        else:
            self.reset(replay=self.rnd.random() < 0.5)


def new_stats():
    return {"pool_reads": 0, "table_errors": 0, "flags": 0, "wrong_reads": 0, "silent_wrong": 0, "false_flags": 0,
            "key_differs": 0, "kop_truncate": 0, "resets": 0, "joint_steps": 0, "restores": collections.Counter(),
            "wrong_by_residue": collections.Counter(), "launch_rows": collections.Counter(),
            "prefill_paths": collections.Counter()}


def merge(a, b):
    for k, v in b.items():
        a[k] = a[k] + v if not isinstance(v, collections.Counter) else a[k] + v


def serving(seed, ops, carry):
    """Two slots sharing one snapshot pool (8 entries), GlmSlot's control, joint steps of one 8-row bank each."""
    rnd = random.Random(seed)
    st = new_stats()
    pool = Pool(8)
    slots = [Slot(st, carry), Slot(st, carry)]
    drv = [Driver(rnd, slots[i], pool, i, st) for i in range(2)]
    for _ in range(ops):
        if rnd.random() < 0.15 and all(d.hist for d in drv):  # a joint step: each bank verifies 8 rows on its slot
            for d in drv:
                d.verify(R=8)
            st["joint_steps"] += 1
        else:
            drv[rnd.randrange(2)].step()
    return st


def batch_runs(seed, carry, runs=4):
    """sample-runs / the joint test: a prompt, its prefix copy, then every run restored from it and >= 64 positions
    of verify steps (the sweep's one-row steps for the last); every residue of the prompt's end."""
    rnd = random.Random(1000 + seed)
    st = new_stats()
    pool = Pool(1)
    s = Slot(st, carry)
    d = Driver(rnd, s, pool, 0, st)
    n = 8192 + (seed % 4) + 4 * rnd.randrange(0, 64)  # depth >= 8,192 at forced_pos residue seed % 4
    d.prefill([d.tok() for _ in range(n)])
    d.hist = list(s.seq)
    prefix, at = s.save(), s.dev
    for run in range(runs):
        s.restore(at, prefix)
        d.hist = d.hist[:at]
        d.anchor = -1
        if run == runs - 1:  # the sweep: one-row steps
            for _ in range(rnd.randrange(1, 40)):
                s.launch(s.dev, [d.tok()], 1)
            continue
        while s.dev < at + 64 + rnd.randrange(0, 40):  # a batch verify run takes every committed row
            d.verify(take_all=True)
    return st


def split_launches(seed):
    """Entries at P, P + 16 and P + 32 before their pool keys (a reordered phase 3): flagged."""
    rnd = random.Random(2000 + seed)
    st = new_stats()
    s = Slot(st, True)
    P = 4 * rnd.randrange(8, 200) + rnd.randrange(4)
    s.commit([rnd.randrange(50) for _ in range(P)])
    for q in range(P):  # the history's entries, as written
        s.table[q] = s.ph[q + 1]
        s.ring[q & MASK] = (q, s.ph[q + 1])
    toks = [rnd.randrange(50) for _ in range(48)]
    written = s.entries(P, toks)  # three 16-row entry launches at P, P + 16, P + 32, back to back
    s.commit(toks)                # the truth of every position: the sequence's prefix hashes
    for i in range(3):            # then each launch's pool keys
        s.pool_keys(P + 16 * i, toks[16 * i:16 * i + 16], written[16 * i:16 * i + 16])
    return st


def residue_scenario(res, carry):
    """A snapshot at a position of residue res, >= 33 positions past it, a restore with or without the ring's copy,
    then one launch at the restored position: K-M1's negative control on the model. Returns the record."""
    rnd = random.Random(3000 + res)
    st = new_stats()
    s = Slot(st, carry)
    at = 8192 + res
    s.commit([rnd.randrange(50) for _ in range(at)])
    for q in range(at):
        s.table[q] = s.ph[q + 1]
        s.ring[q & MASK] = (q, s.ph[q + 1])
    copy = s.save()
    while s.dev < at + 40:  # 40 positions in 16-row launches: every ring row overwritten
        R = min(16, at + 40 - s.dev)
        s.launch(s.dev, [rnd.randrange(50) for _ in range(R)], R)
    s.restore(at, copy)
    s.launch(at, [rnd.randrange(50) for _ in range(16)], 16)
    return s.err, st


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--ops", type=int, default=4000)
    a = ap.parse_args()
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + what)
        ok = ok and cond

    tot = new_stats()
    for seed in range(a.seeds):
        merge(tot, serving(seed, a.ops, True))
    for seed in range(4 * 8):
        merge(tot, batch_runs(seed, True))
    rs = tot["restores"]
    print("carried: %d pool-key reads, %d kOpTruncate, %d resets, joint steps %d; restores (residue, > 32 back): %s"
          % (tot["pool_reads"], tot["kop_truncate"], tot["resets"], tot.get("joint_steps", 0),
             dict(sorted(rs.items()))))
    print("         launch rows %s; prefill paths %s" % (dict(sorted(tot["launch_rows"].items())),
                                                       dict(tot["prefill_paths"])))
    check(tot["table_errors"] == 0, "the table arm reads only the truth (%d errors): the control keeps the engine's "
          "invariant (caches rewritten before they are read)" % tot["table_errors"])
    check(tot["flags"] == 0 and tot["wrong_reads"] == 0 and tot["key_differs"] == 0,
          "with the carry: 0 tag flags, 0 wrong reads, every pool key == the table arm's (%d, %d, %d)"
          % (tot["flags"], tot["wrong_reads"], tot["key_differs"]))
    check(all(rs[(r, far)] > 0 for r in range(4) for far in (False, True)),
          "restores at every residue mod 4, each more than 32 positions after its snapshot and within 32")
    check(all(tot["launch_rows"][R] > 0 for R in range(1, 17)) and tot["prefill_paths"]["chunk"] > 0
          and tot["prefill_paths"]["span"] > 0 and tot.get("joint_steps", 0) > 0 and tot["kop_truncate"] > 0,
          "launches of every width 1 .. 16, both prefill paths, joint banks and kOpTruncates exercised")

    neg = new_stats()
    for seed in range(min(a.seeds, 20)):
        merge(neg, serving(seed, a.ops, False))
    for seed in range(4 * 8):
        merge(neg, batch_runs(seed, False))
    wr = neg["wrong_by_residue"]
    print("not carried: %d wrong reads, %d flags, %d silent; wrong reads by the last restore's residue %s"
          % (neg["wrong_reads"], neg["flags"], neg["silent_wrong"], dict(sorted(wr.items()))))
    check(neg["wrong_reads"] > 0 and neg["silent_wrong"] == 0 and neg["false_flags"] == 0 and neg["table_errors"] == 0,
          "without the carry: every wrong read is flagged (%d wrong, %d silent, %d false flags)"
          % (neg["wrong_reads"], neg["silent_wrong"], neg["false_flags"]))
    check(all(wr[r] > 0 for r in (1, 2, 3)) and wr[0] == 0,
          "wrong reads after restores at residues 1, 2 and 3, never after one at residue 0")

    sp = new_stats()
    for seed in range(50):
        merge(sp, split_launches(seed))
    check(sp["wrong_reads"] > 0 and sp["silent_wrong"] == 0 and sp["flags"] >= sp["wrong_reads"],
          "split launches (entries at P, P + 16, P + 32 before their pool keys): %d wrong reads, all flagged"
          % sp["wrong_reads"])

    for res in range(4):  # the stale rows are those of positions 8192 .. 8192 + res - 1, each overwritten at + 32
        rec, st = residue_scenario(res, False)
        rec2, st2 = residue_scenario(res, True)
        want = None if res == 0 else (8192, 8192 + 32)  # the model meets lane 0 first (the GPU: any stale lane)
        check(rec == want and rec2 is None and st2["wrong_reads"] == 0 and st2["flags"] == 0,
              "residue %d: a restore without the copy %s (record %s); with the copy nothing trips"
              % (res, "trips" if res else "does not trip", rec))
    print("entry_ring_model: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
