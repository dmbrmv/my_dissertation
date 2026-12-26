"""Observation-only A–C screening of the dissertation's 2008–2020 daily hydrographs.

Compare each calendar year with the other complete, nonnegative years at that
gauge. Count each of six signs once per year, irrespective of how often it
occurs. Neither simulated discharge nor water levels enter the screen.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

DATES = pd.date_range("2008-01-01", "2020-12-31")
YEARS = list(range(2008, 2021))
STOPS = [(DATES.get_loc(f"{y}-01-01"), DATES.get_loc(f"{y}-12-31") + 1) for y in YEARS]
WINTER = np.isin(DATES.month, [11, 12, 1, 2, 3, 4])
ORDINARY = ["constant", "linear", "spike"]
CRITICAL = ["negative", "rain", "snow"]
FLAGS = ["negative", *ORDINARY, "rain", "snow"]


def _snow_period(s):
    """Track melt until the first seven days below 10% of the pre-July SWE maximum."""
    # Repeated accumulation above 25% of peak before July postpones the end.
    limit = 181 + int(len(s) == 366)
    top = int(np.argmax(s[:limit]))
    if not np.isfinite(s[:244]).all() or s[top] < 20:
        return None
    last = int(np.flatnonzero(s[:limit] >= 0.25 * s[top])[-1])
    end = 243 + int(len(s) == 366)
    ok = np.flatnonzero(
        np.convolve((s[last:end] <= 0.10 * s[top]).astype(int), np.ones(7, int), "valid") == 7
    )
    if not len(ok):
        return None
    return top, last + int(ok[0])


def grade(n, crit):
    """Return C for any critical flag or two ordinary flags, B for one, A otherwise."""
    return "C" if crit or n >= 2 else "B" if n else "A"


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _pattern(q):
    width = 11
    # Positive plateaus, with the established winter exception.
    flats = []
    for a, b in _spans(np.diff(q) == 0):
        if b - a >= 10 and q[a] > 0 and WINTER[a : b + 1].mean() < 0.8:
            flats.append((a, b))
    # Test each directed segment at its apparent reporting precision.
    m = sliding_window_view(q, width)
    dx = np.diff(m, axis=1)
    ix = np.flatnonzero((dx > 0).all(1) | (dx < 0).all(1))
    straight = []
    if len(ix):
        seg = m[ix]
        vec = np.arange(width, dtype=float) - (width - 1) / 2
        centered = seg - seg.mean(axis=1, keepdims=True)
        resid = centered - (centered * vec).sum(1)[:, None] * vec / (vec @ vec)
        step = np.full(len(ix), 0.000001)
        for power in (5, 4, 3, 2, 1, 0):
            step[(np.abs(seg - seg.round(power)).max(1) < 1e-8)] = 10.0 ** (-power)
        ok = (np.abs(resid).max(1) <= step * 0.5 + 1e-9) & (
            (resid**2).sum(1) <= 0.005 * (centered**2).sum(1) + 1e-18
        )
        for j in ix[ok]:
            if WINTER[j : j + width].mean() >= 0.8:
                continue
            # Merge overlapping windows on a single straight segment.
            if straight and j <= straight[-1][1]:
                straight[-1] = (straight[-1][0], j + width - 1)
            else:
                straight.append((j, j + width - 1))
    return flats, straight


def _spike_days(q, p, s):
    j = (
        np.flatnonzero(
            (q[1:-1] > 2 * np.maximum(q[:-2], q[2:]))
            & (np.abs(q[2:] - q[:-2]) <= 0.1 * np.maximum(q[:-2], q[2:]))
        )
        + 1
    )
    flags = []
    for i in j:
        if i < 15 or i + 15 > len(q):
            continue
        w = q[i - 15 : i + 15]
        if not np.isfinite(w).all():
            continue
        mid = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - mid))
        if q[i] <= mid + 8 * mad:
            continue
        pp = p[i - 14 : i + 1]
        snow = s[i - 15 : i + 1]
        if not np.isfinite(pp).all() or not np.isfinite(snow).all():
            continue
        if pp.sum() < 1 and np.maximum(-np.diff(snow), 0).sum() < 1:
            flags.append(i)
    return flags


def _corr_profile(q, p, clear):
    """Correlate precipitation and discharge at lags of 0 to 14 days."""
    # Only continuously snow-free pairs. The time direction is P[t] -> Q[t+k].
    block = np.r_[0, np.cumsum(~clear)]
    profile = np.full(15, np.nan)
    for lag in range(15):
        ok = block[lag + 1 :] == block[: len(q) - lag]
        if ok.sum() < 30:
            continue
        x = p[: len(q) - lag][ok]
        y = q[lag:][ok]
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        u = x - x.mean()
        v = y - y.mean()
        den = np.sqrt((u @ u) * (v @ v))
        if den > 0:
            profile[lag] = np.clip((u @ v) / den, -1, 1)
    return profile


def _rain_events(q, p, clear, threshold, lag):
    # Greedy strongest day first. No overlap, including each 3-day baseline.
    days = np.flatnonzero(clear & (p > threshold))
    days = days[(days >= 3) & (days + lag < len(p))]
    bad = np.r_[0, np.cumsum(~clear)]
    days = days[bad[days + lag + 1] == bad[days - 3]]
    selected = []
    blocked = np.zeros(len(q), bool)
    for j in days[np.argsort(-p[days], kind="stable")]:
        if blocked[j]:
            continue
        base = q[j - 3 : j].mean()
        peak = q[j : j + lag + 1].max()
        selected.append(bool(peak > 1.10 * base))
        blocked[max(0, j - lag - 3) : j + lag + 4] = True
    return selected


def _melt_stats(q, p, s, per, lag):
    if per is None:
        return None
    a, b = per
    end = b + lag
    v = q[a : end + 1]
    w = s[a] - s[end] + p[a + 1 : end + 1].sum()
    if not (w > 0 and len(v) > 1 and np.isfinite(v).all()):
        return None
    return {"w": w, "amp": np.ptp(np.quantile(v, [0.05, 0.95])), "k": v.sum() / w}


def _year_stats(q, p, swe, clear):
    period = _snow_period(swe)
    delay = np.nan
    if period:
        start, end = period
        sub = q[start : end + 31]
        if np.isfinite(sub).all() and np.ptp(sub) > 0:
            delay = max(0, start + int(sub.argmax()) - end)
    profile = _corr_profile(q, p, clear)
    # Correlation only determines response timing, never a grade by itself.
    lag = int(np.nanargmax(profile)) if np.any(profile > 0) else None
    return {"period": period, "delay": delay, "lag": lag, "wet": p[clear & (p > 0)]}


def _snow_check(row, current, ref, q, layer, p, swe):
    delays = [r["delay"] for r in ref if np.isfinite(r["delay"])]
    lag = int(np.clip(np.ceil(np.median(delays)), 14, 30)) if len(delays) >= 5 else 14

    def stats(r):
        sl = r["slice"]
        return _melt_stats(layer[sl], p[sl], swe[sl], r["period"], lag)

    row["lag_snow"] = lag
    if current["period"]:
        start, finish = current["period"]
        start += current["slice"].start
        end = current["slice"].start + finish + lag
        window = slice(start, end + 1)
        row.update(
            start=DATES[start].date(),
            end=DATES[end].date(),
            max_swe=swe[start],
            Q_peak=q[window].max(),
            peak_day=DATES[start + q[window].argmax()].date(),
            depth=layer[window].sum(),
        )
    val = stats(current)
    if not val:
        return
    hist = [m for r in ref if (m := stats(r))]
    row.update(val)
    row["snow_refs"] = len(hist)
    if len(hist) < 5:
        return
    for k in ("w", "amp", "k"):
        row["med_" + k] = np.median([h[k] for h in hist])
    row["snow_checked"] = bool(row["med_amp"] > 0 and row["med_k"] > 0)
    row["snow"] = bool(
        row["snow_checked"]
        and val["w"] >= row["med_w"]
        and val["amp"] < 0.5 * row["med_amp"]
        and val["k"] < 0.5 * row["med_k"]
    )


def _rain_check(row, current, ref, q, p, clear):
    wet = np.concatenate([r["wet"] for r in ref])
    threshold = np.quantile(wet, 0.90) if len(wet) else np.nan
    lags = [r["lag"] for r in ref if r["lag"] is not None]
    lag = int(np.clip(np.ceil(np.median(lags)), 1, 14)) if len(lags) >= 5 else 7

    def showers(r):
        sl = r["slice"]
        return _rain_events(q[sl], p[sl], clear[sl], threshold, lag)

    own = showers(current)
    counts = [showers(r) for r in ref]
    n, hits = len(own), sum(own)
    rn = sum(map(len, counts))
    rh = sum(map(sum, counts))
    yrs = sum(bool(k) for k in counts)
    check = n >= 5 and rn >= 25 and yrs >= 5 and len(lags) >= 5
    row.update(
        rain_p90=threshold,
        lag_rain=lag,
        n_rain=n,
        hits=hits,
        hist_n=rn,
        hist_hits=rh,
        hist_yrs=yrs,
        rain_checked=check,
        rain=bool(check and hits == 0 and 2 * rh >= rn),
    )


def _inputs(daily):
    if not daily.index.equals(DATES):
        raise ValueError("Expected daily 2008–2020 dates in order, with gaps represented by NaN")
    q, layer, p, t, swe = (daily[k].to_numpy(dtype=float) for k in ("cms", "q", "p", "t", "swe"))
    if not np.array_equal(np.isnan(q), np.isnan(layer)):
        raise ValueError("Discharge and runoff depth must have the same gaps")
    if np.isinf(q).any() or np.isinf(layer).any():
        raise ValueError("Infinite discharge or runoff depth")
    if any(np.isinf(x).any() or (x < 0).any() for x in (p, swe)):
        raise ValueError("Negative or infinite precipitation or SWE")
    if not all(np.isfinite(x).all() for x in (p[:-1], t, swe)):
        raise ValueError("Missing forcing outside the known MSWEP endpoint")
    return q, layer, p, t, swe


def assess_gauge(gauge_id: str, daily: pd.DataFrame) -> pd.DataFrame:
    """Return 13 annual rows for one gauge, with separate missing-data statuses.

    The daily index must match DATES. Columns: cms (m³/s), q (runoff depth in
    mm/day), p (MSWEP mm/day), t (ERA5-Land °C), swe (ERA5-Land mm).
    Annual flags use the calendar observations. Coverage of the model test
    ends on 30 December 2020. A missing final day alone never excludes a year.
    """
    q, layer, p, t, swe = _inputs(daily)
    negative = (q < 0) | (layer < 0)
    clear = np.isfinite(q) & ~negative & np.isfinite(p) & (t > 1) & (swe <= 1)
    flat, linear = _pattern(q)
    spikes = _spike_days(q, p, swe)
    annual = []
    for year, (a, b) in zip(YEARS, STOPS, strict=True):
        end = b - int(year == 2020)
        sl = slice(a, end if year == 2020 and np.isnan(q[-1]) else b)
        info = _year_stats(q[sl], p[sl], swe[sl], clear[sl])
        info.update(
            year=year,
            slice=sl,
            gaps=int(np.isnan(q[a:end]).sum()),
            days=end - a,
            n_negative=int(negative[sl].sum()),
        )
        annual.append(info)
    rows = []
    for info in annual:
        ref = [r for r in annual if r is not info and not r["gaps"] and not r["n_negative"]]
        a, b = info["slice"].start, info["slice"].stop
        row = {
            "gauge_id": gauge_id,
            "year": info["year"],
            "n_ref": len(ref),
            "q_gaps": info["gaps"],
            "n_obs": info["days"] - info["gaps"],
            "negative": bool(info["n_negative"]),
            "n_negative": info["n_negative"],
            "n_constant": sum(left < b and right >= a for left, right in flat),
            "n_linear": sum(left < b and right >= a for left, right in linear),
            "n_spike": sum(a <= j < b for j in spikes),
            "rain": False,
            "snow": False,
            "rain_checked": False,
            "snow_checked": False,
            "grade": None,
        }
        for flag in ORDINARY:
            row[flag] = bool(row["n_" + flag])
        rows.append(row)
        if info["gaps"] or len(ref) < 5:
            row["status"] = "gap" if info["gaps"] else "ref"
            continue

        if not row["negative"]:
            _snow_check(row, info, ref, q, layer, p, swe)
            _rain_check(row, info, ref, q, p, clear)
        row["n_signs"] = sum(row[col] for col in ORDINARY)
        row["critical"] = sum(row[col] for col in CRITICAL)
        row["grade"] = row["status"] = grade(row["n_signs"], row["critical"])
    return pd.DataFrame(rows)


def period_grades(annual: pd.DataFrame) -> pd.DataFrame:
    """Count graded years per gauge and use the worse mode in ties. Keep ungraded gauges."""
    if (
        annual.duplicated(["gauge_id", "year"]).any()
        or not annual.grade.dropna().isin(list("ABC")).all()
    ):
        raise ValueError("Expected distinct A–C gauge-years or missing grades")
    counts = pd.crosstab(annual.gauge_id, annual.grade).reindex(
        index=annual.gauge_id.unique(), columns=list("CBA"), fill_value=0
    )
    counts["grade"] = counts.idxmax(axis=1).where(counts.sum(axis=1) > 0)
    return counts[["A", "B", "C", "grade"]].reset_index()
