import itertools, time
import numpy as np
from transit import make_times, default_bounds
from agent import make_windows, all_window_fishers, score, make_prior, my_beam, my_uniform, my_random

failures = []
def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    if not cond:
        failures.append(name)

def ld(F):                                   # plain-NumPy log det, independent of agent.score
    sign, val = np.linalg.slogdet(F)
    return val if sign > 0 else -np.inf

# ---------------- 1. toy example: greedy trap ----------------
print("\n--- 1. toy example ---")
f_toy = np.eye(2)
stack_toy = np.array([np.diag([3., 3.]), np.diag([10., 0.]), np.diag([0., 10.])])
avail_toy = np.arange(3)

chosen, order, F, s = my_beam(f_toy, stack_toy, 2, 1, avail_toy)
check("width 1: first pick is window 0", order[0] == 0, f"order {order}")
check("width 1: score = ln14 + ln4", abs(s - (np.log(14) + np.log(4))) < 1e-9, f"{s:.4f}")

chosen, order, F, s = my_beam(f_toy, stack_toy, 2, 2, avail_toy)
check("width 2: finds {1, 2}", set(chosen) == {1, 2}, f"chosen {sorted(chosen)}")
check("width 2: score = 2 ln 11", abs(s - 2 * np.log(11)) < 1e-9, f"{s:.4f}")

# ---------------- setup: real stack at the truth ----------------
theta_true = np.array([0.1, 0.3, 8.0, 3.0, 1.5])
sigma = 1e-3
times = make_times(3.0, n_periods=3, cadence=0.0025)
windows = make_windows(times, 0.025)
stack = np.asarray(all_window_fishers(theta_true, windows, sigma))
F0 = make_prior(*default_bounds(theta_true))
avail = np.arange(len(windows))
menu = np.where(np.trace(stack, axis1=1, axis2=2) > 0)[0]
print(f"\n{len(windows)} windows, {len(menu)} carry information (expect 18)")

# ---------------- 2. output is valid ----------------
print("\n--- 2. valid output ---")
budget = 6
stack_copy, F0_copy = stack.copy(), F0.copy()
t = time.perf_counter()
chosen, order, F, s = my_beam(F0, stack, budget, 5, avail)
print(f"width 5, budget {budget}: {time.perf_counter() - t:.2f} s, order {list(order)}")
idx = list(order)
check("returns budget windows", len(order) == budget)
check("no repeated windows", len(set(order)) == len(order))
check("set matches order", set(chosen) == set(order))
check("all chosen are available", all(i in avail for i in order))
check("only informative windows chosen", all(i in menu for i in order))
check("matrix = F0 + sum of chosen", np.allclose(F, F0 + stack[idx].sum(axis=0), rtol=1e-12))
check("score = recomputed score", abs(s - ld(F0 + stack[idx].sum(axis=0))) < 1e-8)
check("stack not modified", np.array_equal(stack, stack_copy))
check("f_base not modified", np.array_equal(F0, F0_copy))

# ---------------- 3. width 1 is greedy ----------------
print("\n--- 3. width 1 = greedy ---")
def hand_greedy(F_base, stack, budget, avail):
    F, picks, gains = F_base.copy(), [], []
    for _ in range(budget):
        rest = [i for i in avail if i not in picks]
        vals = [ld(F + stack[i]) for i in rest]
        j = int(np.argmax(vals))
        gains.append(vals[j] - ld(F))
        picks.append(rest[j])
        F = F + stack[rest[j]]
    return picks, ld(F), gains

g_order, g_score, g_gains = hand_greedy(F0, stack, budget, avail)
_, order, _, s = my_beam(F0, stack, budget, 1, avail)
check("width 1 score = hand greedy", abs(s - g_score) < 1e-8, f"{s:.4f} vs {g_score:.4f}")
check("width 1 order = hand greedy", list(order) == g_order, f"{list(order)} vs {g_order}")
check("greedy gains never increase",
      all(g_gains[i + 1] <= g_gains[i] + 1e-9 for i in range(len(g_gains) - 1)),
      np.round(g_gains, 3))

# ---------------- 4. beam vs brute force ----------------
print("\n--- 4. brute force on the informative menu ---")
small = 4
best, best_combo = -np.inf, None
for combo in itertools.combinations(menu, small):
    v = ld(F0 + stack[list(combo)].sum(axis=0))
    if v > best:
        best, best_combo = v, combo
print(f"optimum over C({len(menu)},{small}): {best:.4f} at {best_combo}")
for w in [1, 2, 5, 20]:
    s_w = my_beam(F0, stack, small, w, menu)[3]
    check(f"width {w} <= optimum", s_w <= best + 1e-8, f"{s_w:.4f} (gap {best - s_w:.2e})")
s_all = my_beam(F0, stack, small, 10**6, menu)[3]
check("unlimited width = optimum", abs(s_all - best) < 1e-8, f"{s_all:.4f}")

# ---------------- 5. availability ----------------
print("\n--- 5. availability ---")
first = g_order[0]
order_m = my_beam(F0, stack, budget, 3, avail[avail != first])[1]
check("removed window never chosen", first not in order_m, f"removed {first}")

# ---------------- 6. edge cases ----------------
print("\n--- 6. edge cases ---")
r = my_beam(F0, stack, 0, 3, avail)
check("budget 0 returns empty schedule", len(r[1]) == 0 and abs(r[3] - ld(F0)) < 1e-9)
r = my_beam(F0, stack, 5, 3, np.array([2, 7]))
check("budget capped at len(avail)", sorted(r[1]) == [2, 7], f"{list(r[1])}")

print(f"\n{len(failures)} failure(s): {failures}" if failures else "\nall passed")

# ---------------- 7. uniform ----------------
print("\n--- 7. uniform ---")
full = np.arange(len(windows))

chosen, order, F, s = my_uniform(F0, stack, 6, full)
check("full range: expected windows", list(order) == [0, 72, 144, 215, 287, 359], f"{list(order)}")
check("full range: misses every transit (zero gain)", abs(s - ld(F0)) < 1e-9, f"gain {s - ld(F0):.3g}")
check("F is one 5x5 matrix", np.shape(F) == (5, 5), f"shape {np.shape(F)}")
check("F = F0 + sum of chosen", np.allclose(F, F0 + stack[list(order)].sum(axis=0)))
check("score = recomputed", abs(s - ld(F)) < 1e-9)
check("chosen matches order", chosen == frozenset(order))

order = my_uniform(F0, stack, 3, np.arange(100, 200))[1]
check("positions mapped to window numbers", list(order) == [100, 150, 199], f"{list(order)}")

gappy = np.array([0, 1, 2, 4, 6, 7, 8, 9])
order = my_uniform(F0, stack, 3, gappy)[1]
check("works on an avail with gaps", list(order) == [0, 4, 9], f"{list(order)}")

check("list input = array input",
      list(my_uniform(F0, stack, 6, list(full))[1]) == list(my_uniform(F0, stack, 6, full)[1]))

check("deterministic", my_uniform(F0, stack, 6, full)[1] == my_uniform(F0, stack, 6, full)[1])

r = my_uniform(F0, stack, 0, full)
check("budget 0: empty, prior score", len(r[1]) == 0 and np.allclose(r[2], F0) and abs(r[3] - ld(F0)) < 1e-9)

r = my_uniform(F0, stack, 50, np.array([5, 9, 13]))
check("budget capped at len(avail)", list(r[1]) == [5, 9, 13], f"{list(r[1])}")

small = np.arange(20)
ok = all(len(my_uniform(F0, stack, b, small)[1]) == b for b in range(0, 21))
check("returns exactly budget windows for every budget 0..20", ok)

ok = all(my_uniform(F0, stack, b, small)[1][0] == 0 and my_uniform(F0, stack, b, small)[1][-1] == 19
         for b in range(2, 21))
check("first and last available window always included (budget >= 2)", ok)

stack_copy, F0_copy = stack.copy(), F0.copy()
my_uniform(F0, stack, 6, full)
check("inputs not modified", np.array_equal(stack, stack_copy) and np.array_equal(F0, F0_copy))

# exploration, not pass/fail: how often does uniform get lucky?
print("\nuniform hits vs budget (informative windows touched, gain):")
for b in [4, 6, 8, 10, 12, 16, 20, 30]:
    _, o, _, sb = my_uniform(F0, stack, b, full)
    hits = sum(i in menu for i in o)
    print(f"  budget {b:2d}: {hits} hit(s), gain {sb - ld(F0):6.2f}")

# ---------------- 8. random ----------------
print("\n--- 8. random ---")
full = np.arange(len(windows))
gappy = np.array([0, 1, 2, 4, 6, 7, 8, 9])

o1 = my_random(F0, stack, 6, full, np.random.default_rng(0))[1]
o2 = my_random(F0, stack, 6, full, np.random.default_rng(0))[1]
o3 = my_random(F0, stack, 6, full, np.random.default_rng(1))[1]
check("same seed -> same windows", o1 == o2, f"{list(o1)}")
check("different seed -> different windows", o1 != o3, f"{list(o3)}")

g = np.random.default_rng(0)
a, b = my_random(F0, stack, 6, full, g)[1], my_random(F0, stack, 6, full, g)[1]
check("same generator advances between calls", a != b)

n_diff = sum(my_random(F0, stack, 6, full, np.random.default_rng(s))[1] !=
             my_random(F0, stack, 6, full, np.random.default_rng(s + 1))[1] for s in range(50))
check("seeds give different schedules (50 pairs)", n_diff == 50, f"{n_diff}/50 differ")

chosen, order, F, s = my_random(F0, stack, 6, full, np.random.default_rng(2))
check("exactly budget windows", len(order) == 6)
check("no repeats", len(set(order)) == len(order))
check("all in avail", all(i in full for i in order))
check("chosen matches order", chosen == frozenset(order))
check("F is one 5x5 matrix", np.shape(F) == (5, 5), f"shape {np.shape(F)}")
check("F = F0 + sum of chosen", np.allclose(F, F0 + stack[list(order)].sum(axis=0)))
check("score = recomputed", abs(s - ld(F)) < 1e-9)

ok = all(set(my_random(F0, stack, 4, gappy, np.random.default_rng(s))[1]) <= set(gappy) for s in range(200))
check("gappy avail: only available windows, 200 seeds", ok)

r = my_random(F0, stack, 0, full, np.random.default_rng(0))
check("budget 0: empty, prior score", len(r[1]) == 0 and np.allclose(r[2], F0) and abs(r[3] - ld(F0)) < 1e-9)

r = my_random(F0, stack, 50, np.array([5, 9, 13]), np.random.default_rng(0))
check("budget capped: returns all of avail", sorted(r[1]) == [5, 9, 13], f"{list(r[1])}")

r = my_random(F0, stack, 8, full, np.random.default_rng(3))[1]
check("draw order kept (not sorted)", list(r) != sorted(r), f"{list(r)}")

stack_copy, F0_copy = stack.copy(), F0.copy()
my_random(F0, stack, 6, full, np.random.default_rng(0))
check("inputs not modified", np.array_equal(stack, stack_copy) and np.array_equal(F0, F0_copy))

# uniformity: every window should be picked about equally often
counts = np.zeros(20)
for s in range(4000):
    for i in my_random(F0, stack, 5, np.arange(20), np.random.default_rng(s))[1]:
        counts[i] += 1
expected = 4000 * 5 / 20
check("each window picked ~equally often", np.all(np.abs(counts - expected) < 5 * np.sqrt(expected)),
      f"min {counts.min():.0f}, max {counts.max():.0f}, expected {expected:.0f}")

# statistics: how often does random get lucky?
print("\nrandom over 2000 seeds:")
for b in [4, 6, 8, 12]:
    gains, hits = [], 0
    for s in range(2000):
        _, o, _, sb = my_random(F0, stack, b, full, np.random.default_rng(s))
        gains.append(sb - ld(F0))
        hits += any(i in menu for i in o)
    gains = np.array(gains)
    p_theory = 1 - np.prod([(342 - j) / (360 - j) for j in range(b)])
    print(f"  budget {b:2d}: hit rate {hits / 2000:.3f} (theory {p_theory:.3f}), "
          f"mean gain {gains.mean():5.2f}, median {np.median(gains):5.2f}, max {gains.max():5.2f}")
    if b == 6:
        check("budget 6 hit rate ~ theory", abs(hits / 2000 - p_theory) < 0.03)