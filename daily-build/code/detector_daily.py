#!/usr/bin/env python
"""detector_daily.py - the daily coupling detector (RSE resubmission build).

Implements the merged advisor specification (advisor-methods/) with the
parameters pre-set in daily-build/BUILD_LOG.md:

- pixel-level daily processing on the native CCI 0.25 deg grid; counties
  are formed only at the end, as area-weighted aggregates of pixel scores.
- drydown diagnostics per pixel: exponential fits on rain-free drydown
  segments give the drydown timescale tau and a critical moisture theta*.
- wetting-response curve R(theta_before) per pixel from its own rain
  events: dSM per mm of rain as a function of antecedent moisture.
- hysteretic state machine on the day-of-year percentile series: dry
  entry pct<=20 for >=10 valid days (exit pct>30); wet entry pct>=80 for
  >=5 valid days with >=10 mm forcing rain over the entry window
  (exit pct<70). Quality-masked days cannot change state.
- coupling per transition is a RESPONSE statistic, not adjacency:
  D->W: response anomaly A = observed wetting / R-predicted wetting;
  W->D: drydown acceleration rho = tau_clim / tau_new, discounted when
  atmospheric demand (reference ET percentile) is itself extreme.
  Temporal lag enters only as a gate exp(-dt / (2 tau)).
- pixel season score = 1 - prod(1 - s_i) over the season's transitions.

Exploratory choices are the ones flagged in BUILD_LOG.md (durations,
percentile cuts, the ln(1.5) response-deviation scale, the 0.5 demand
discount). Nothing here is tuned against the validation events.
"""
import numpy as np
import pandas as pd

LN15 = np.log(1.5)

# ---- pre-set parameters (BUILD_LOG.md) ----
P_DRY_IN, P_DRY_OUT = 20.0, 30.0
P_WET_IN, P_WET_OUT = 80.0, 70.0
N_DRY, N_WET = 10, 5
WET_RAIN_MIN = 10.0        # mm over the wet-entry window
GAP_RESET = 20             # invalid days that reset an entry run
SEASON_MONTHS = (4, 10)    # Apr 1 - Oct 31


def doy_percentile_matrix(sm, dates, window=15):
    """Day-of-year percentile of each valid day within the pixel's own
    history. sm: (npix, ndays) float32 with NaN. dates: DatetimeIndex.
    Returns pct: (npix, ndays) float32 in [0, 100], NaN where sm is NaN.

    Method: reshape to (npix, nyears, 366) by day-of-year; for each doy,
    pool all years' values within +/- window days, sort, and rank each
    year's value by searchsorted (fraction of pool <= value)."""
    years = dates.year.values
    doy = dates.dayofyear.values
    uy = np.unique(years)
    yix = np.searchsorted(uy, years)
    npix, ndays = sm.shape
    M = np.full((npix, len(uy), 366), np.nan, dtype=np.float32)
    M[:, yix, doy - 1] = sm
    pct = np.full_like(M, np.nan)
    for d in range(366):
        lo = max(0, d - window)
        hi = min(366, d + window + 1)
        pool = M[:, :, lo:hi].reshape(npix, -1)          # (npix, yrs*win)
        vals = M[:, :, d]                                 # (npix, yrs)
        cnt = np.isfinite(pool).sum(axis=1)               # (npix,)
        for j in range(len(uy)):
            v = vals[:, j]
            ok = np.isfinite(v) & (cnt > 0)
            if not ok.any():
                continue
            # rank = number of finite pool values <= v (ties count fully)
            r = (np.where(np.isfinite(pool), pool, np.inf)
                 <= v[:, None]).sum(axis=1)
            pct[:, j, d] = np.where(ok, 100.0 * r / np.maximum(cnt, 1),
                                    np.nan)
    out = np.full((npix, ndays), np.nan, dtype=np.float32)
    out[:, :] = pct[:, yix, doy - 1]
    return out


def _drydown_segments(sm, pr, min_len=10, rain_max=1.0):
    """Yield (start, end) index pairs of rain-free declining segments."""
    n = len(sm)
    dry = (pr < rain_max)
    segs = []
    i = 0
    while i < n:
        if dry[i]:
            j = i
            while j + 1 < n and dry[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                v = sm[i:j + 1]
                ok = np.isfinite(v)
                if ok.mean() >= 0.8 and np.nanmax(v) > np.nanmin(v):
                    # require net decline from first to last valid value
                    vv = v[ok]
                    if vv[0] > vv[-1]:
                        segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def _smooth5(x):
    """5-day centred rolling mean, NaN-aware (drydown fitting only).

    Daily CCI retrievals carry enough day-to-day noise that log-linear
    drydown fits on the raw series fail the R^2 gate at pixel level
    (pilot diagnostic, 2026-12-15: median segment R^2 0.27 raw). Drydown
    fitting therefore operates on a 5-day smoothed series, uniformly in
    the climatological diagnostics and in the per-transition estimator,
    so tau_new and tau_clim stay commensurate. State detection and the
    wetting-response curve keep raw daily values."""
    v = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(v)
    vv = np.where(ok, v, 0.0)
    k = np.ones(5)
    num = np.convolve(vv, k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~ok] = np.nan
    return out


def _fit_tau(sm_seg, floor):
    """Drydown timescale from a Theil-Sen slope of ln(sm - floor) on the
    5-day smoothed segment. Returns (tau, q) or None, where q is the
    share of pairwise slopes that are negative (a robust decline-
    consistency measure in [0, 1] replacing the OLS R^2 gate, which
    daily retrieval noise defeats: pilot median segment R^2 was 0.27
    raw / 0.67 smoothed, with coverage still too low)."""
    v = _smooth5(sm_seg)
    ok = np.isfinite(v)
    if ok.sum() < 8:
        return None
    t = np.arange(len(v), dtype=np.float64)[ok]
    y = v[ok] - floor
    y = np.maximum(y, 0.001)
    ly = np.log(y)
    dt = t[None, :] - t[:, None]
    dy = ly[None, :] - ly[:, None]
    iu = np.triu_indices(len(t), k=1)
    slopes = dy[iu] / dt[iu]
    b = float(np.median(slopes))
    if b >= -1e-4:
        return None
    q = float(np.mean(slopes < 0))
    return -1.0 / b, q


def pixel_diagnostics(sm, pr):
    """Per-pixel drydown diagnostics and wetting-response curve.

    sm, pr: (ndays,) float arrays (NaN allowed in sm).
    Returns dict with tau (days), theta_star, R_bins (5,), R_edges,
    n_events, n_segments; NaNs where not estimable."""
    out = {"tau": np.nan, "theta_star": np.nan, "n_segments": 0,
           "n_events": 0, "R_bins": np.full(5, np.nan),
           "R_edges": np.full(6, np.nan)}
    valid = sm[np.isfinite(sm)]
    if len(valid) < 365:
        return out
    floor = float(np.nanpercentile(valid, 2))
    segs = _drydown_segments(sm, pr)
    taus, starts, ks = [], [], []
    for (a, b) in segs:
        f = _fit_tau(sm[a:b + 1], floor)
        if f is None or f[1] < 0.6:
            continue
        tau, _ = f
        if not (1.0 <= tau <= 120.0):
            continue
        taus.append(tau)
        ks.append(1.0 / tau)
        starts.append(np.nanmean(sm[a:a + 3]))
    out["n_segments"] = len(taus)
    if len(taus) >= 5:
        out["tau"] = float(np.median(taus))
        # theta*: moisture where the recession rate k falls to half its
        # high-moisture value (binned medians of k vs segment start theta)
        st = np.array(starts); kk = np.array(ks)
        edges = np.nanpercentile(valid, [10, 30, 50, 70, 90])
        med = []
        for lo, hi in zip([-np.inf, *edges], [*edges, np.inf]):
            m = (st > lo) & (st <= hi)
            med.append(np.median(kk[m]) if m.sum() >= 3 else np.nan)
        med = np.array(med, dtype=float)
        if np.isfinite(med[-1]) and med[-1] > 0:
            half = 0.5 * med[-1]
            below = np.where(np.isfinite(med) & (med <= half))[0]
            out["theta_star"] = float(edges[below[0] - 1]) if len(below) and below[0] > 0 \
                else float(np.nanpercentile(valid, 10))
    # wetting-response events
    ev_th, ev_r = [], []
    n = len(sm)
    pr0 = np.where(np.isfinite(pr), pr, 0.0)
    for t in range(2, n - 2):
        if pr0[t] >= 5.0 and pr0[t - 2:t].sum() < 2.0:
            # event total: consecutive days >= 1 mm, max 5 days
            tot, k = 0.0, 0
            while t + k < n and k < 5 and pr0[t + k] >= 1.0:
                tot += pr0[t + k]; k += 1
            if tot < 5.0:
                continue
            ant = np.nan
            for s in range(t - 1, max(t - 4, -1), -1):
                if np.isfinite(sm[s]):
                    ant = sm[s]; break
            after = sm[t:min(t + 3, n)]
            if not np.isfinite(ant) or not np.any(np.isfinite(after)):
                continue
            dsm = np.nanmax(after) - ant
            if dsm > 0:
                ev_th.append(ant); ev_r.append(dsm / tot)
    out["n_events"] = len(ev_th)
    if len(ev_th) >= 15:
        th = np.array(ev_th); rr = np.array(ev_r)
        edges = np.quantile(th, [0, .2, .4, .6, .8, 1.0])
        edges[0] -= 1e-6; edges[-1] += 1e-6
        out["R_edges"] = edges
        for b in range(5):
            m = (th > edges[b]) & (th <= edges[b + 1])
            if m.sum() >= 3:
                out["R_bins"][b] = float(np.median(rr[m]))
    return out


def predict_wetting(diag, theta_before, rain_mm):
    """R-predicted dSM for a wetting episode; NaN if not estimable."""
    if not np.isfinite(theta_before) or rain_mm <= 0:
        return np.nan
    bins, edges = diag["R_bins"], diag["R_edges"]
    if np.all(np.isnan(bins)):
        return np.nan
    b = np.searchsorted(edges, theta_before, side="right") - 1
    b = min(max(b, 0), 4)
    r = bins[b]
    if not np.isfinite(r):  # fall back to nearest finite bin
        fin = np.where(np.isfinite(bins))[0]
        if len(fin) == 0:
            return np.nan
        r = bins[fin[np.argmin(np.abs(fin - b))]]
    return float(r * rain_mm)


def run_state_machine(pct, sm, pr, eto_pct, diag, dates):
    """Run the hysteretic state machine for one pixel over the full record.

    pct: (ndays,) percentile series; sm, pr: raw series; eto_pct:
    day-of-year percentile of reference ET (for the demand cross-check).
    A transition is recorded when an extreme-state entry completes and
    the most recent completed extreme spell was of the opposite state;
    the lag is the number of whole days between that spell's last day
    and the arriving spell's first day, and enters the score only
    through the gate exp(-lag / (2 tau)).
    Returns the transitions whose midpoint (arriving spell start) falls
    in a growing season (Apr-Oct), plus the full state series."""
    n = len(pct)
    state = np.zeros(n, dtype=np.int8)  # 0 neutral, 1 dry, 2 wet
    cur = 0
    run_d = run_w = 0
    run_d_start = run_w_start = -1
    last_gap = 0
    transitions = []
    spell_start = -1
    prev_spell = None  # (state, start_ix, end_ix) of last completed spell
    for t in range(n):
        v = pct[t]
        if not np.isfinite(v):
            last_gap += 1
            if last_gap > GAP_RESET:
                run_d = run_w = 0
            state[t] = cur
            continue
        last_gap = 0
        # exits first: a spell that exits today ended yesterday
        if cur == 1 and v > P_DRY_OUT:
            prev_spell = (1, spell_start, t - 1)
            cur = 0
        elif cur == 2 and v < P_WET_OUT:
            prev_spell = (2, spell_start, t - 1)
            cur = 0
        # entry runs
        if v <= P_DRY_IN:
            if run_d == 0:
                run_d_start = t
            run_d += 1
        else:
            run_d = 0
        if v >= P_WET_IN:
            if run_w == 0:
                run_w_start = t
            run_w += 1
        else:
            run_w = 0
        new_state = 0
        start = -1
        if cur != 1 and run_d >= N_DRY:
            new_state, start = 1, run_d_start
        elif cur != 2 and run_w >= N_WET \
                and np.nansum(pr[run_w_start:t + 1]) >= WET_RAIN_MIN:
            new_state, start = 2, run_w_start
        if new_state:
            if cur in (1, 2):  # direct switch: departing spell ends at t-1
                prev_spell = (cur, spell_start, t - 1)
            if prev_spell is not None and prev_spell[0] != new_state:
                lag = start - prev_spell[2] - 1
                kind = "D2W" if new_state == 2 else "W2D"
                transitions.append(_make_transition(
                    kind, prev_spell, start, sm, pr, eto_pct, diag, dates,
                    lag_days=max(lag, 0), arrive_end=t))
            cur = new_state
            spell_start = start
            run_d = run_w = 0
        state[t] = cur
    in_season = []
    for tr in transitions:
        mid = dates[tr["mid_ix"]]
        if SEASON_MONTHS[0] <= mid.month <= SEASON_MONTHS[1]:
            tr["year"] = int(mid.year)
            in_season.append(tr)
    return in_season, state


def _make_transition(kind, prev_spell, trans_start, sm, pr, eto_pct, diag,
                     dates, lag_days=0, arrive_end=None):
    """Score one transition. prev_spell: (state, start_ix, end_ix) of the
    departing spell; trans_start: first day of the arriving spell's entry
    run; arrive_end: day the entry run completed."""
    tr = {"kind": kind, "spell_start_ix": int(prev_spell[1]),
          "spell_end_ix": int(prev_spell[2]),
          "trans_start_ix": int(trans_start),
          "mid_ix": int(trans_start), "score": np.nan,
          "lag_days": int(lag_days)}
    tau = diag["tau"]
    gate = float(np.exp(-lag_days / (2.0 * tau))) \
        if np.isfinite(tau) and tau > 0 else np.nan
    tr["gate"] = gate
    if kind == "D2W":
        dry_end = prev_spell[2]
        end = arrive_end if arrive_end is not None else trans_start
        sm_before = sm[dry_end] if np.isfinite(sm[dry_end]) else np.nan
        if not np.isfinite(sm_before):  # nearest valid day at/before dry end
            for s in range(dry_end, max(dry_end - 6, -1), -1):
                if np.isfinite(sm[s]):
                    sm_before = sm[s]; break
        after = sm[trans_start:min(end + 3, len(sm))]
        sm_after = np.nanmax(after) if np.any(np.isfinite(after)) else np.nan
        rain_ep = float(np.nansum(pr[dry_end + 1:end + 1]))
        pred = predict_wetting(diag, sm_before, rain_ep)
        if np.isfinite(sm_before) and np.isfinite(sm_after) \
                and np.isfinite(pred) and pred > 0.002 \
                and np.isfinite(gate):
            A = (sm_after - sm_before) / pred
            if A > 0:
                dev = abs(np.log(A))
                tr["score"] = float(gate * dev / (dev + LN15))
                tr["A"] = float(A)
                tr["rain_ep_mm"] = rain_ep
    else:  # W2D: drydown acceleration of the arriving dry spell
        valid = sm[np.isfinite(sm)]
        tau_new, method = np.nan, None
        if len(valid) > 0 and np.isfinite(tau) and tau > 0:
            floor = float(np.nanpercentile(valid, 2))
            # primary: Theil-Sen drydown fit over the arriving dry
            # spell's own first 45 days (the spell's measured drydown
            # rate; robust to rain interruptions within the window)
            f = _fit_tau(sm[trans_start:min(trans_start + 45, len(sm))],
                         floor)
            if f is not None and f[1] >= 0.5 and 1.0 <= f[0] <= 120.0:
                tau_new, method = f[0], "spell45"
            # fallback: first rain-free drydown segment beginning
            # within 45 days of the spell's start
            if method is None:
                win_end = min(trans_start + 75, len(sm))
                for (a, b) in _drydown_segments(sm[trans_start:win_end],
                                                pr[trans_start:win_end]):
                    if a > 45:
                        break
                    f = _fit_tau(sm[trans_start + a:trans_start + b + 1],
                                 floor)
                    if f is not None and f[1] >= 0.6 \
                            and 1.0 <= f[0] <= 120.0:
                        tau_new, method = f[0], "segment"
                        break
        if method is not None and np.isfinite(gate):
            rho = tau / tau_new
            dev = abs(np.log(rho))
            s_resp = dev / (dev + LN15)
            ep = eto_pct[trans_start:min(trans_start + 60, len(sm))]
            ep = ep[np.isfinite(ep)]
            demand = float(np.mean(ep)) if len(ep) else np.nan
            disc = 0.5 if (np.isfinite(demand) and demand >= 80.0) else 1.0
            tr["score"] = float(gate * s_resp * disc)
            tr["score_nodisc"] = float(gate * s_resp)
            tr["rho"] = float(rho)
            tr["demand_pct"] = demand
            tr["w2d_method"] = method
    return tr


def season_scores(transitions):
    """Aggregate a pixel's in-season transitions to per-year scores.
    Returns dict year -> (score_all, score_D2W, score_W2D, n_trans)."""
    by_year = {}
    for tr in transitions:
        y = tr["year"]
        by_year.setdefault(y, []).append(tr)
    out = {}
    for y, trs in by_year.items():
        def agg(lst):
            ss = [t["score"] for t in lst if np.isfinite(t["score"])]
            if not ss:
                return np.nan
            return float(1.0 - np.prod([1.0 - min(max(s, 0.0), 1.0) for s in ss]))
        out[y] = (agg(trs),
                  agg([t for t in trs if t["kind"] == "D2W"]),
                  agg([t for t in trs if t["kind"] == "W2D"]),
                  len(trs))
    return out
