"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file in MAKEFUN_INPUT_DIR (default /input)
and writes {"label": ..., "onset_time": ...} to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

The pipeline, on log amplitudes:
  1. split readings into active and inactive (a low floor far below the operating level);
  2. rules A and B of the brief on the active readings, glitches included;
  3. drop isolated glitches and restart transients, giving the clean series;
  4. rule C: a short elevated tail at the very end;
  5. fit step, spike and rise models to the binned clean series and pick the label, then refine the onset.
"""

import json
import math
import os
import sys

LN = math.log
STEP_MIN = LN(1.15)  # smallest lasting change that is not negligible drift
SPIKE_MIN = LN(1.25)  # smallest peak of a genuine spike
FLOOR_GAP = LN(4.0)  # a value gap at least this wide separates an inactive floor from the operating level
FLOOR_RATIO = LN(6.0)  # and the two clusters' medians differ at least this much
TRANSIENT_DAYS = 1.5  # a restart transient decays within this long; a longer elevation is no transient
POWERS = (1.0, 1.5, 2.0, 3.0)  # shapes of a rise: linear to strongly accelerating
ACCEL_POWER = 2.0  # a rise fitted this convex or more dates its onset by the power hinge
RISE_SIGMAS = 2.0  # how far beyond noise the last third must stand above the middle third to keep rising


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    h = n // 2
    return s[h] if n % 2 else 0.5 * (s[h - 1] + s[h])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def floor_threshold(values):
    """The value below which a reading is an inactive floor reading, or None when there is no floor."""
    s = sorted(values)
    n = len(s)
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        if s[i + 1] <= s[i]:
            continue
        if n - (i + 1) < 2:
            continue
        g = LN(s[i + 1]) - LN(s[i])
        if g > best_gap:
            best_gap, best_i = g, i
    if best_i < 0 or best_gap < FLOOR_GAP:
        return None
    lo, hi = s[: best_i + 1], s[best_i + 1:]
    if LN(median(hi)) - LN(median(lo)) < FLOOR_RATIO:
        return None
    return math.sqrt(s[best_i] * s[best_i + 1])


def split_active(t, v):
    """Indices of active readings (low glitches included, flagged) and the set of low-glitch indices."""
    n = len(t)
    thr = floor_threshold(v)
    if thr is None:
        return list(range(n)), set()
    low = [x < thr for x in v]
    active, low_glitch = [], set()
    for i in range(n):
        if not low[i]:
            active.append(i)
            continue
        prev_active = i > 0 and not low[i - 1]
        next_active = i < n - 1 and not low[i + 1]
        if prev_active and next_active:
            active.append(i)
            low_glitch.add(i)
    return active, low_glitch


def recurring_levels(ts, ys):
    """The log threshold between two recurring operating levels the series keeps switching between, or None.

    Two levels recur when an Otsu split of the log values separates them clearly and both keep coming back across
    the whole span, as opposed to a change, where one level gives way to the other once."""
    n = len(ys)
    if n < 20:
        return None
    s = sorted(ys)
    total = sum(s)
    mean = total / n
    var = sum((x - mean) ** 2 for x in s) / n
    if var <= 0:
        return None
    best, cut, acc = -1.0, None, 0.0
    for i in range(1, n):
        acc += s[i - 1]
        if s[i] <= s[i - 1]:
            continue
        w0, w1 = i / n, (n - i) / n
        m0, m1 = acc / i, (total - acc) / (n - i)
        between = w0 * w1 * (m1 - m0) ** 2
        if between > best:
            best, cut = between, (i, m0, m1, 0.5 * (s[i - 1] + s[i]))
    if cut is None:
        return None
    i, m0, m1, thr = cut
    if m1 - m0 < LN(2.5) or best / var < 0.7 or min(i, n - i) < 5:
        return None
    hi = [y >= thr for y in ys]
    runs = sum(1 for k in range(1, n) if hi[k] != hi[k - 1])
    if runs < 8:
        return None
    t0, t1 = ts[0], ts[-1]
    quarters = [[False, False] for _ in range(4)]
    for x, h in zip(ts, hi):
        q = min(3, int(4 * (x - t0) / (t1 - t0 + 1e-12)))
        quarters[q][1 if h else 0] = True
    if sum(1 for q in quarters if q[0]) < 3 or sum(1 for q in quarters if q[1]) < 3:
        return None
    return thr


def noise_sigma(y):
    """Robust noise of a log series from its first differences."""
    if len(y) < 3:
        return 0.05
    d = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    return max(0.01, 1.4826 * median(d) / math.sqrt(2.0))


def high_glitches(t, y):
    """Indices (into the given series) of readings far from both their earlier and later neighbours."""
    n = len(y)
    sig = noise_sigma(y)
    thr = max(LN(1.6), 4.0 * sig)
    out = set()
    for i in range(n):
        before = [y[j] for j in range(max(0, i - 3), i) if t[i] - t[j] <= 5.0]
        after = [y[j] for j in range(i + 1, min(n, i + 4)) if t[j] - t[i] <= 5.0]
        if not before or not after:
            continue
        db = y[i] - median(before)
        da = y[i] - median(after)
        if abs(db) > thr and abs(da) > thr and (db > 0) == (da > 0):
            out.add(i)
    return out


def restart_transients(t, v, active, inactive_before):
    """Active indices that are restart transients: elevated readings in the first days after an inactive spell."""
    out = set()
    pos = {idx: k for k, idx in enumerate(active)}
    for k, idx in enumerate(active):
        restart = idx in inactive_before or (k > 0 and t[idx] - t[active[k - 1]] > 4.0)
        if not restart or k == 0:
            continue
        t0 = t[idx]
        later = [v[j] for j in active[k:] if t0 + TRANSIENT_DAYS < t[j] <= t0 + TRANSIENT_DAYS + 7.0]
        if len(later) < 3:
            later = [v[j] for j in active[k:] if t[j] > t0 + TRANSIENT_DAYS][:10]
        if len(later) < 3:
            continue
        ref = median(later)
        for j in active[k:]:
            if t[j] > t0 + TRANSIENT_DAYS:
                break
            if v[j] > ref * 1.08:
                out.add(j)
    del pos
    return out


def binned(ts, ys):
    """Median log value per time bin, so dense bursts weigh as much as sparse stretches."""
    span = ts[-1] - ts[0]
    width = max(0.25, span / 240.0)
    bt, by, groups = [], [], []
    cur_t, cur_y, start = [], [], None
    for a, b in zip(ts, ys):
        if start is None or a - start >= width:
            if cur_t:
                groups.append((cur_t, cur_y))
            cur_t, cur_y, start = [], [], a
        cur_t.append(a)
        cur_y.append(b)
    if cur_t:
        groups.append((cur_t, cur_y))
    for gt, gy in groups:
        bt.append(gt[len(gt) // 2])
        by.append(median(gy))
    return bt, by, [g[0][0] for g in groups], [g[0][-1] for g in groups]


class Prefix:
    def __init__(self, y):
        self.s1 = [0.0]
        self.s2 = [0.0]
        for x in y:
            self.s1.append(self.s1[-1] + x)
            self.s2.append(self.s2[-1] + x * x)

    def sse(self, i, j):
        n = j - i
        if n <= 0:
            return 0.0
        s = self.s1[j] - self.s1[i]
        return (self.s2[j] - self.s2[i]) - s * s / n

    def mean(self, i, j):
        return (self.s1[j] - self.s1[i]) / (j - i)


def fit_step(by, kmin):
    m = len(by)
    p = Prefix(by)
    best = None
    for k in range(kmin, m - kmin + 1):
        e = p.sse(0, k) + p.sse(k, m)
        if best is None or e < best[0]:
            best = (e, k, p.mean(0, k), p.mean(k, m))
    return best


def fit_spike(by, kmin):
    m = len(by)
    p = Prefix(by)
    best = None
    for k1 in range(kmin, m - 2 * kmin + 1):
        for k2 in range(k1 + 2, m - kmin + 1):
            a, b, c = p.mean(0, k1), p.mean(k1, k2), p.mean(k2, m)
            if b <= a or b <= c:
                continue
            e = p.sse(0, k1) + p.sse(k1, k2) + p.sse(k2, m)
            if best is None or e < best[0]:
                best = (e, k1, k2, a, b, c)
    return best


def stays_above(smooth, thr):
    """The first bin from which the smooth curve stays above thr to the end."""
    i = len(smooth) - 1
    while i > 0 and smooth[i - 1] > thr:
        i -= 1
    return i


def power_hinge(bt, by, base, k0, k1):
    """The best fit of a flat baseline that gives way to a rise a + b * max(0, t - tau)^p, on amplitudes relative to
    the base, over tau at bins k0..k1-1 and p in POWERS: (bin of tau, p), or None."""
    ys = [math.exp(y - base) for y in by]
    n = len(ys)
    my = sum(ys) / n
    best = None
    for k in range(max(1, k0), min(k1, n - 2)):
        tau = bt[k]
        for p in POWERS:
            xs = [(x - tau) ** p if x > tau else 0.0 for x in bt]
            mx = sum(xs) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            if sxx <= 0:
                continue
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            if sxy <= 0:
                continue
            e = -sxy * sxy / sxx  # the SSE up to the constant sum of (y - my)^2
            if best is None or e < best[0]:
                best = (e, k, p)
    return None if best is None else (best[1], best[2])


def refine_onset(bt, by, k, base, level, frac=0.5):
    """The bin where the baseline departs, walking back from bin k while bins stay above base + frac of the jump."""
    jump = level - base
    thr = base + frac * jump
    i = k
    while i > 0:
        prev = by[max(0, i - 2):i]
        if median(prev) > thr:
            i -= 1
        else:
            break
    return i


def classify(t, v):
    n = len(t)
    active, low_glitch = split_active(t, v)
    # Rule A: fewer than 15 active readings (glitches during active periods count).
    if len(active) < 15:
        return 'insufficient_data', None
    # Rule B: active span under 14 days (glitches kept as timestamps).
    t_first, t_last = t[active[0]], t[active[-1]]
    if t_last - t_first < 14.0:
        return 'insufficient_data', None

    act_set = set(active)
    inactive_before = set()
    for i in range(1, n):
        if i in act_set and (i - 1) not in act_set:
            inactive_before.add(i)
    proper = [i for i in active if i not in low_glitch]
    level_thr = recurring_levels([t[i] for i in proper], [LN(v[i]) for i in proper])
    if level_thr is not None:
        proper = [i for i in proper if LN(v[i]) >= level_thr]
    ys = [LN(v[i]) for i in proper]
    ts = [t[i] for i in proper]
    hg = high_glitches(ts, ys)
    proper = [proper[k] for k in range(len(proper)) if k not in hg]
    trans = restart_transients(t, v, proper, inactive_before)
    clean = [i for i in proper if i not in trans]
    if len(clean) < 8:
        return 'insufficient_data', None

    ct = [t[i] for i in clean]
    cy = [LN(v[i]) for i in clean]

    tail_label = rule_c(ct, cy, t_last)
    if tail_label is not None:
        cut_t, count = tail_label
        head_t = [x for x in ct if x < cut_t]
        head_y = [cy[i] for i in range(len(ct)) if ct[i] < cut_t]
        label, onset = detect_change(head_t, head_y, lambda x: confirmed(t, active, x))
        if label not in (None, 'no_change') and confirmed(t, active, onset):
            return label, onset
        return 'insufficient_data', None

    label, onset = detect_change(ct, cy, lambda x: confirmed(t, active, x))
    if label is None:
        return 'no_change', None
    if label == 'no_change':
        return label, None
    if not confirmed(t, active, onset):
        return 'insufficient_data', None
    return label, onset


def confirmed(t, active, onset):
    pre = [t[i] for i in active if t[i] < onset]
    post = [t[i] for i in active if t[i] >= onset]
    if len(pre) < 6 or pre[-1] - pre[0] < 10.0:
        return False
    if len(post) < 7 or post[-1] - post[0] < 14.0:
        return False
    return True


def rule_c(ct, cy, t_last):
    """(time the elevated tail starts, its size) when the series ends on a short upward departure, else None."""
    n = len(ct)
    if n < 10:
        return None
    for size in range(2, 6):
        tail = cy[n - size:]
        before_t = [ct[i] for i in range(n - size) if ct[i] >= ct[n - size - 1] - 10.0]
        before = cy[n - size - len(before_t):n - size]
        if len(before) < 4:
            before = cy[max(0, n - size - 6):n - size]
        base = median(before)
        spread = max(LN(1.1), 3.0 * noise_sigma(before))
        if min(tail) - base <= max(LN(1.3), spread):
            continue
        # The reading just before the tail must not already be elevated (the tail is exactly `size` long).
        if n - size - 1 >= 0 and cy[n - size - 1] - base > max(LN(1.3), spread) * 0.5:
            continue
        # A return to an earlier high regime does not count.
        earlier = cy[: n - size]
        if earlier and quantile(earlier, 0.95) >= median(tail) - LN(1.1):
            return None
        mid = 0.5 * (ct[n - size - 1] + ct[n - size])
        if t_last - mid < 7.0:
            return ct[n - size], size
        return None
    return None


def detect_change(ct, cy, ok):
    if len(ct) < 8:
        return None, None
    bt, by, b_start, b_end = binned(ct, cy)
    m = len(bt)
    if m < 8:
        return None, None
    kmin = max(2, m // 40)
    step = fit_step(by, kmin)
    if step is None:
        return None, None
    k = step[1]
    smooth = smoothed(bt, by)
    for k1, k2 in spike_candidates(bt, by, smooth, kmin):
        found = spike_test(bt, by, smooth, b_start, b_end, k1, k2)
        if found is not None and ok(found):
            return 'spike_recovery', found
    base = median(by[:k])
    post = list(range(k, m))
    end = median([by[i] for i in part(bt, post, 0.75, 1.0)])
    if end - base < STEP_MIN:
        return 'no_change', None
    i = refine_onset(bt, by, k, base, end)
    h = stays_above(smooth, base + 0.1 * (end - base))
    if still_rising(bt, by, min(h, i), base):
        # An accelerating rise departs too gently for a threshold to date it: date it by the power hinge.
        fit = power_hinge(bt, by, base, h - 60, h + 1)
        if fit is not None and fit[1] >= ACCEL_POWER:
            h = fit[0]
        return 'sustained_rise', onset_time(b_start, b_end, h)
    return 'step_stable', onset_time(b_start, b_end, i)


def still_rising(bt, by, i, base):
    """Whether the level keeps rising through the end after onset bin i: the last third of the post-onset window
    stands clearly (beyond noise, and by a tenth of the gain) above the middle third."""
    post = list(range(i, len(bt)))
    if len(post) < 6:
        return False
    mid = [by[j] for j in part(bt, post, 1.0 / 3.0, 2.0 / 3.0)]
    last = [by[j] for j in part(bt, post, 2.0 / 3.0, 1.0)]
    if len(mid) < 2 or len(last) < 2:
        return False
    m2, m3 = median(mid), median(last)
    sig = noise_sigma([by[j] for j in post])
    se = 1.25 * sig * math.sqrt(1.0 / len(mid) + 1.0 / len(last))
    gain = math.exp(m3 - base) - 1.0
    if gain <= 0 or m3 - m2 < max(LN(1.05), RISE_SIGMAS * se):
        return False
    return (math.exp(m3 - base) - math.exp(m2 - base)) / gain > 0.1


def part(bt, idx, lo, hi):
    """The bins of idx whose time falls in the [lo, hi] fraction of idx's time range (at least one bin)."""
    t0, t1 = bt[idx[0]], bt[idx[-1]]
    a, b = t0 + lo * (t1 - t0), t0 + hi * (t1 - t0)
    sel = [i for i in idx if a <= bt[i] <= b]
    return sel or [idx[-1]]


def smoothed(bt, by):
    """A running median over about a day (at least three bins) of the binned series."""
    m = len(bt)
    out = []
    for i in range(m):
        lo, hi = i, i
        while lo > 0 and (bt[i] - bt[lo - 1] <= 0.5 or i - lo < 1):
            lo -= 1
        while hi < m - 1 and (bt[hi + 1] - bt[i] <= 0.5 or hi - i < 1):
            hi += 1
        out.append(median(by[lo:hi + 1]))
    return out


def spike_candidates(bt, by, smooth, kmin):
    """(start, end) bin ranges that may hold a spike: the best three-level fit, and the global peak of the smooth
    curve with the stretch around it that stands above the level before it."""
    out = []
    fit = fit_spike(by, kmin)
    if fit is not None:
        out.append((fit[1], fit[2]))
    m = len(bt)
    inner = [i for i in range(kmin, m - kmin) if bt[i] < bt[0] + 0.92 * (bt[-1] - bt[0])]
    if inner:
        p = max(inner, key=lambda i: smooth[i])
        base = median(by[:p])
        thr = base + 0.3 * (smooth[p] - base)
        s = p
        while s > 1 and smooth[s - 1] > thr:
            s -= 1
        e = p + 1
        while e < m and smooth[e] > thr:
            e += 1
        if s >= 2:
            out.append((s, e))
    return out


def spike_test(bt, by, smooth, b_start, b_end, k1, k2):
    """The onset of a genuine spike that starts at bin k1 and recovers, or None."""
    m = len(bt)
    base = median(by[:k1])
    peak_i = max(range(k1, k2), key=lambda i: smooth[i])
    peak = smooth[peak_i]
    rise = peak - base
    if rise < SPIKE_MIN or peak_i >= m - 2:
        return None
    end = median([by[i] for i in part(bt, list(range(peak_i, m)), 0.6, 1.0)])
    if end - base > 0.6 * rise:
        return None
    # The elevation is genuine: several readings over more than a day stand above half the rise.
    high = [i for i in range(k1, m) if by[i] > base + 0.5 * rise]
    if len(high) < 3 or b_end[high[-1]] - b_start[high[0]] < 1.0:
        return None
    i = refine_onset(bt, by, k1, base, peak, 0.3)
    return onset_time(b_start, b_end, i)


def onset_time(b_start, b_end, i):
    """The onset: between the last reading before bin i and its first reading."""
    if i <= 0:
        return b_start[0]
    return 0.5 * (b_end[i - 1] + b_start[i])


def solve(text):
    data = json.loads(text)
    t = [float(x) for x in data['timestamps']]
    v = [float(x) for x in data['values']]
    label, onset = classify(t, v)
    if label in ('sustained_rise', 'step_stable', 'spike_recovery'):
        onset = min(max(onset, t[0]), t[-1])
        onset = round(onset, 4)
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    return json.dumps({'label': label, 'onset_time': onset})


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name), encoding='utf-8') as f:
            text = f.readline()
        try:
            out = solve(text)
        except Exception as err:  # never lose a case to a crash: fall back to the commonest safe answer
            print(f'{name}: {err}', file=sys.stderr)
            out = json.dumps({'label': 'no_change', 'onset_time': None})
        with open(os.path.join(out_dir, name[:-3] + '.out'), 'w', encoding='utf-8') as f:
            f.write(out + '\n')


if __name__ == '__main__':
    main()
