"""
Author: shikuku daniel
Data source: USDSS National Diabetes Indicators (data.gov)
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats


try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError as exc: 
    raise ImportError(
        "This page needs plotly. Install it with: pip install plotly"
    ) from exc

DATA_PATH = "cleaned_Diabetes_Indicators.csv"


YEAR_BINS = [1999, 2009, 2017, 2024]
YEAR_LABELS = ["Early (2000-2009)", "Middle (2010-2017)", "Recent (2018-2024)"]



@st.cache_data(show_spinner="Loading USDSS indicators...")
def _tc_load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned indicator file (cached across reruns)."""
    df = pd.read_csv(path)
    for col in ("Year",):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def unique_sorted(df: pd.DataFrame, col: str) -> list:
    """Sorted unique non-null values of a column."""
    return sorted(df[col].dropna().astype(str).unique().tolist())


def pick_default(options: list, patterns: list, fallback_index: int = 0) -> int:
    """Index of the first option containing any pattern (case-insensitive)."""
    for pattern in patterns:
        for i, opt in enumerate(options):
            if pattern.lower() in opt.lower():
                return i
    return fallback_index


def fmt_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def stars(p: float | None) -> str:
    if p is None or np.isnan(p):
        return ""
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def build_series(
    df: pd.DataFrame,
    indicator: str,
    other_strat: str | None = None,
    unit: str | None = None,
    age: str | None = None,
    race: str | None = None,
    sex: str | None = None,
    education: str | None = None,
    population: str | None = None,
) -> pd.DataFrame:
    """
    One national time series for a single indicator + stratum.

    Returns DataFrame[Year, Estimate, Lower Limit, Upper Limit] (means over any
    duplicate rows, e.g. the same year from different data sources).
    """
    sub = df[df["Indicator"] == indicator]
    if unit is not None:
        sub = sub[sub["Unit"] == unit]
    for col, val in (
        ("Age", age),
        ("Race", race),
        ("Sex", sex),
        ("Education", education),
        ("Population", population),
    ):
        if val is not None:
            sub = sub[sub[col].astype(str) == str(val)]
    if other_strat is not None:
        sub = sub[sub["Other Stratification"].astype(str) == str(other_strat)]
    if sub.empty:
        return pd.DataFrame(
            {"Year": [], "Estimate": [], "Lower Limit": [], "Upper Limit": []}
        )
    out = (
        sub.groupby("Year", as_index=False)
        .agg(
            Estimate=("Estimate", "mean"),
            **{
                "Lower Limit": ("Lower Limit", "mean"),
                "Upper Limit": ("Upper Limit", "mean"),
            },
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    return out


def trend_statistics(years, values) -> dict | None:
    """
    Full trend summary of one annual series.

    Returns slope (OLS per year), robust Theil-Sen slope, R2, Kendall tau
    (Mann-Kendall monotonic trend test), endpoint changes and a plain-English
    direction label. Needs >= 3 points.
    """
    years = np.asarray(pd.Series(years).dropna(), dtype=float)
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(years) < 3 or len(years) != len(values):
        return None

    lr = stats.linregress(years, values)
    ts_slope, ts_intercept, ts_lo, ts_hi = stats.theilslopes(values, years)
    tau, tau_p = stats.kendalltau(years, values)
    first_val, last_val = float(values[0]), float(values[-1])
    span = float(years[-1] - years[0])
    first3 = float(np.mean(values[:3]))
    last3 = float(np.mean(values[-3:]))

    pct_change = (
        (last_val - first_val) / first_val * 100.0 if first_val != 0 else np.nan
    )
    cagr = (
        (last_val / first_val) ** (1.0 / span) - 1.0
        if first_val > 0 and last_val > 0 and span > 0
        else np.nan
    )

    if lr.pvalue < 0.05:
        direction = "Rising" if lr.slope > 0 else "Falling"
    else:
        direction = "No significant trend"

    return {
        "n_years": int(len(years)),
        "first_year": int(years[0]),
        "last_year": int(years[-1]),
        "first_value": first_val,
        "last_value": last_val,
        "mean_first_3": first3,
        "mean_last_3": last3,
        "total_change": last_val - first_val,
        "pct_change": pct_change,
        "cagr": cagr,
        "ols_slope": lr.slope,
        "ols_intercept": lr.intercept,
        "ols_p": lr.pvalue,
        "r2": lr.rvalue**2,
        "theil_sen_slope": ts_slope,
        "theil_sen_ci": (ts_lo, ts_hi),
        "kendall_tau": tau,
        "kendall_p": tau_p,
        "direction": direction,
    }


def era_comparison(years, values, break_year: int = 2020) -> dict | None:
    """
    Compare the series before vs. on/after a break year (default 2020, the
    COVID-19 era boundary used in the report).

    Welch t-test when both sides have >= 3 points, otherwise means only.
    """
    years = np.asarray(pd.Series(years).dropna(), dtype=float)
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(years) != len(values) or len(values) == 0:
        return None
    pre = values[years < break_year]
    post = values[years >= break_year]
    out = {
        "break_year": break_year,
        "pre_n": len(pre),
        "post_n": len(post),
        "pre_mean": float(np.mean(pre)) if len(pre) else np.nan,
        "post_mean": float(np.mean(post)) if len(post) else np.nan,
        "diff": np.nan,
        "pct_point_diff": np.nan,
        "test": "n/a",
        "statistic": np.nan,
        "p_value": np.nan,
    }
    if len(pre) and len(post):
        out["diff"] = out["post_mean"] - out["pre_mean"]
        out["pct_point_diff"] = out["diff"]
        if len(pre) >= 3 and len(post) >= 3:
            t, p = stats.ttest_ind(post, pre, equal_var=False)
            out.update(test="Welch t-test", statistic=t, p_value=p)
        elif len(pre) >= 2 and len(post) >= 2:
            u, p = stats.mannwhitneyu(post, pre)
            out.update(test="Mann-Whitney U", statistic=u, p_value=p)
    return out


def indicator_matrix(series_dict: dict) -> pd.DataFrame:
    """
    Align several indicator series into a Year x Indicator matrix.
    series_dict: {label: DataFrame[Year, Estimate]}.
    Uses only years present in EVERY series (inner join).
    """
    if not series_dict:
        return pd.DataFrame()
    frames = [
        s.set_index("Year")["Estimate"].rename(label)
        for label, s in series_dict.items()
        if isinstance(s, pd.DataFrame) and not s.empty
    ]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1, join="inner").sort_index()


def correlation_matrices(mat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Pearson and Spearman correlation matrices plus the Pearson p-value matrix.
    NaN-safe: pairs need >= 3 overlapping years.
    """
    cols = list(mat.columns)
    pearson = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    spearman = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    pvals = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i == j:  # diagonal: correlation with itself
                pearson.iloc[i, j] = 1.0
                spearman.iloc[i, j] = 1.0
                pvals.iloc[i, j] = 0.0
                continue
            pair = mat[[a, b]].dropna()
            if len(pair) < 3:
                continue
            r, p = stats.pearsonr(pair[a].to_numpy(), pair[b].to_numpy())
            rho, _ = stats.spearmanr(pair[a].to_numpy(), pair[b].to_numpy())
            pearson.iloc[i, j] = float(np.asarray(r).reshape(-1)[0])
            pvals.iloc[i, j] = float(np.asarray(p).reshape(-1)[0])
            spearman.iloc[i, j] = float(np.asarray(rho).reshape(-1)[0])
    return pearson, spearman, pvals


def lagged_cross_correlation(s1: pd.Series, s2: pd.Series, max_lag: int = 5) -> pd.DataFrame:
    """
    Year-lagged cross-correlation between two annual series (pd.Series indexed
    by Year). Positive lag = series 2 LEADS series 1 by `lag` years (its value
    from `lag` years earlier is matched to series 1 now).
    """
    lo = int(min(s1.index.min(), s2.index.min()))
    hi = int(max(s1.index.max(), s2.index.max()))
    full_years = pd.Index(np.arange(lo, hi + 1), name="Year")
    a = s1.reindex(full_years).astype(float)
    b = s2.reindex(full_years).astype(float)

    rows = []
    for lag in range(-int(max_lag), int(max_lag) + 1):
        y = b.shift(lag)
        pair = pd.concat([a, y], axis=1).dropna()
        if len(pair) >= 3:
            r, p = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
        else:
            r, p = np.nan, np.nan
        rows.append({"lag": lag, "r": r, "p_value": p, "n_overlap": len(pair)})
    return pd.DataFrame(rows)


def _freq_options(sub: pd.DataFrame, col: str, prefer: list | None = None) -> list:
    """
    Options of a column ordered by record count (most frequent first), with the
    preferred value (e.g. "All", "Crude", "Not Specified") pulled to the top.
    Ordering by frequency makes the default always a well-populated stratum.
    """
    if sub.empty:
        return []
    opts = sub[col].astype(str).value_counts().index.tolist()
    if prefer:
        for p in prefer:
            if p in opts:
                opts = [p] + [o for o in opts if o != p]
                break
    return opts


def series_controls(df: pd.DataFrame, key_prefix: str = "", title: str = "Series") -> dict:
    """
    Controls to define ONE indicator series. Options cascade down the strata
    (indicator -> unit -> population -> subgroup -> age/race/sex/education) and
    default to the most frequent value, so the default selection is always a
    valid, well-populated combination.

    Returns a dict with the chosen strata and the built DataFrame under "series".
    """
    st.markdown(f"**{title}**")
    topics = unique_sorted(df, "topic")
    topic = st.selectbox("Topic", topics, key=f"{key_prefix}_topic")
    inds = unique_sorted(df[df["topic"] == topic], "Indicator")
    indicator = st.selectbox("Indicator", inds, key=f"{key_prefix}_indicator")

    sub = df[df["Indicator"] == indicator]
    unit = st.selectbox(
        "Unit", _freq_options(sub, "Unit"), key=f"{key_prefix}_unit"
    )
    sub = sub[sub["Unit"].astype(str) == unit]

    population = st.selectbox(
        "Population", _freq_options(sub, "Population"), key=f"{key_prefix}_pop"
    )
    sub = sub[sub["Population"].astype(str) == population]

    strats = _freq_options(
        sub, "Other Stratification", prefer=["Not Specified", "Not Available"]
    )
    other_strat = None
    if len(strats) > 1:
        other_strat = st.selectbox(
            "Clinical subgroup (Other Stratification)", strats, key=f"{key_prefix}_strat"
        )
    elif strats:
        other_strat = strats[0]
    if other_strat is not None:
        sub = sub[sub["Other Stratification"].astype(str) == other_strat]

    age = st.selectbox(
        "Age basis", _freq_options(sub, "Age", prefer=["Crude"]), key=f"{key_prefix}_age"
    )
    race = st.selectbox(
        "Race/ethnicity", _freq_options(sub, "Race", prefer=["All"]), key=f"{key_prefix}_race"
    )
    sex = st.selectbox(
        "Sex", _freq_options(sub, "Sex", prefer=["All"]), key=f"{key_prefix}_sex"
    )
    education = st.selectbox(
        "Education", _freq_options(sub, "Education", prefer=["All"]), key=f"{key_prefix}_edu"
    )

    series = build_series(
        df, indicator=indicator, other_strat=other_strat, unit=unit, age=age,
        race=race, sex=sex, education=education, population=population,
    )
    if series.empty:
        st.caption("No records for this stratum combination - try another option above.")
    else:
        st.caption(
            f"{len(series)} years: {int(series['Year'].min())}-"
            f"{int(series['Year'].max())}"
        )
    return {
        "topic": topic, "indicator": indicator, "unit": unit,
        "other_strat": other_strat, "age": age, "race": race, "sex": sex,
        "education": education, "population": population, "series": series,
    }


def _series_label(cfg: dict) -> str:
    label = cfg["indicator"]
    if cfg["other_strat"] and str(cfg["other_strat"]) not in (
        "Not Specified", "Not Available", "nan",
    ):
        label += f" | {cfg['other_strat']}"
    return label


def plot_trend_with_ci(series: pd.DataFrame, label: str, rolling: int | None = None) -> go.Figure:
    """Line chart with a shaded 95% CI ribbon and optional rolling mean."""
    fig = go.Figure()
    if series.empty:
        return fig
    s = series.sort_values("Year")
    if {"Lower Limit", "Upper Limit"}.issubset(s.columns) and s[["Lower Limit", "Upper Limit"]].notna().any().any():
        fig.add_trace(
            go.Scatter(
                x=pd.concat([s["Year"], s["Year"][::-1]]),
                y=pd.concat([s["Upper Limit"], s["Lower Limit"][::-1]]),
                fill="toself", fillcolor="rgba(31,119,180,0.15)",
                line=dict(width=0), hoverinfo="skip", name="95% CI",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=s["Year"], y=s["Estimate"], mode="lines+markers",
            name=label, line=dict(color="#1f77b4"),
        )
    )
    if rolling and rolling > 1 and len(s) >= rolling:
        rm = s["Estimate"].rolling(rolling, center=True).mean()
        fig.add_trace(
            go.Scatter(
                x=s["Year"], y=rm, mode="lines", name=f"{rolling}-yr rolling mean",
                line=dict(color="#ff7f0e", dash="dash"),
            )
        )
    fig.update_layout(
        title=label, xaxis_title="Year", yaxis_title="Estimate",
        template="plotly_white", hovermode="x unified", height=480,
    )
    return fig


def _tab_trend_explorer(df: pd.DataFrame) -> None:
    st.subheader("Trend Explorer")
    st.caption(
        "One indicator series over time with its published 95% confidence "
        "interval. All strata selectable - defaults follow the report "
        "(national, crude, all races/sexes/education)."
    )
    left, right = st.columns([1, 3])
    with left:
        cfg = series_controls(df, key_prefix="te_")
    with right:
        series = cfg["series"]
        if series.empty:
            st.warning(
                "No records match this combination of strata. Try a different "
                "subgroup, age basis or population - some strata only exist "
                "for certain data sources (e.g. hospital data has no education "
                "breakdown)."
            )
            return
        rolling = st.slider("Rolling mean window (years, 1 = off)", 1, 7, 1)
        fig = plot_trend_with_ci(
            series, _series_label(cfg), rolling=None if rolling == 1 else rolling
        )
        st.plotly_chart(fig, width='stretch')

        tab_tbl, tab_yoy = st.tabs(["Series values", "Year-over-year change"])
        with tab_tbl:
            show = series.copy()
            show["YoY change"] = show["Estimate"].diff()
            st.dataframe(show, width='stretch')
            st.download_button(
                "Download series CSV",
                show.to_csv(index=False).encode(),
                file_name=f"series_{cfg['indicator'].replace(' ', '_')}.csv",
                mime="text/csv",
            )
        with tab_yoy:
            yoy = series.copy()
            yoy["YoY change"] = yoy["Estimate"].diff()
            yoy["YoY %"] = yoy["Estimate"].pct_change() * 100
            yoy["Direction"] = np.where(
                yoy["YoY change"] > 0, "Increase", "Decrease"
            )
            fig2 = px.bar(
                yoy, x="Year", y="YoY change",
                title="Year-over-year change in estimate", color="Direction",
                color_discrete_map={"Increase": "#d62728", "Decrease": "#2ca02c"},
            )
            fig2.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig2, width='stretch')


def _tab_trend_statistics(df: pd.DataFrame) -> None:
    st.subheader("Trend Statistics")
    st.caption(
        "OLS slope, robust Theil-Sen slope, R2, Kendall tau (Mann-Kendall trend "
        "test), endpoint change, CAGR, and a pre/post era comparison (default "
        "break year 2020 = COVID-19 era, as in the report)."
    )
    left, right = st.columns([1, 3])
    with left:
        cfg = series_controls(df, key_prefix="ts_")
        break_year = st.slider("Era break year", 2005, 2023, 2020)
    series = cfg["series"]
    if series.empty:
        with right:
            st.warning("No records match this combination of strata.")
        return

    stats_dict = trend_statistics(series["Year"], series["Estimate"])
    era = era_comparison(series["Year"], series["Estimate"], break_year=break_year)

    with right:
        if stats_dict is None:
            st.warning("Need at least 3 years of data for trend statistics.")
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Direction", stats_dict["direction"],
            f"{stats_dict['ols_slope']:+.2f} / yr" if stats_dict["ols_slope"] is not None else None,
        )
        c2.metric(
            "Total change",
            f"{stats_dict['total_change']:+.1f}",
            f"{stats_dict['pct_change']:+.1f}%",
        )
        c3.metric("R2 (OLS)", f"{stats_dict['r2']:.3f}")
        c4.metric(
            "Kendall tau", f"{stats_dict['kendall_tau']:+.2f}",
            f"p = {fmt_p(stats_dict['kendall_p'])}",
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"First value ({stats_dict['first_year']})",
            f"{stats_dict['first_value']:.1f}",
        )
        m2.metric(
            f"Latest value ({stats_dict['last_year']})",
            f"{stats_dict['last_value']:.1f}",
        )
        m3.metric(
            "Mean first 3 yrs", f"{stats_dict['mean_first_3']:.1f}",
            f"vs last 3: {stats_dict['mean_last_3']:.1f}",
        )
        m4.metric(
            "CAGR",
            f"{stats_dict['cagr'] * 100:+.1f}% / yr"
            if not np.isnan(stats_dict["cagr"]) else "n/a",
        )

        st.markdown("#### Era comparison")
        if era:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric(f"Mean before {break_year}", f"{era['pre_mean']:.1f}")
            e2.metric(f"Mean {break_year}+", f"{era['post_mean']:.1f}")
            e3.metric("Difference", f"{era['diff']:+.1f}")
            e4.metric(era["test"], f"p = {fmt_p(era['p_value'])}")
            st.caption(
                f"n = {era['pre_n']} years before vs {era['post_n']} years "
                "on/after the break. Welch t-test (or Mann-Whitney U when a "
                "side has fewer than 3 points)."
            )

        st.markdown("#### Regression detail")
        detail = pd.DataFrame(
            {
                "Statistic": [
                    "OLS slope (per year)", "OLS p-value", "Theil-Sen slope (robust)",
                    "Theil-Sen 95% CI low", "Theil-Sen 95% CI high",
                    "Kendall tau (Mann-Kendall)", "Kendall p-value",
                    "Years of data",
                ],
                "Value": [
                    f"{stats_dict['ols_slope']:+.3f}",
                    fmt_p(stats_dict["ols_p"]),
                    f"{stats_dict['theil_sen_slope']:+.3f}",
                    f"{stats_dict['theil_sen_ci'][0]:+.3f}",
                    f"{stats_dict['theil_sen_ci'][1]:+.3f}",
                    f"{stats_dict['kendall_tau']:+.3f}",
                    fmt_p(stats_dict["kendall_p"]),
                    str(stats_dict["n_years"]),
                ],
            }
        )
        st.dataframe(detail, width='stretch', hide_index=True)


def _tab_trend_by_group(df: pd.DataFrame) -> None:
    st.subheader("Trend by Group")
    st.caption(
        "Compare the same indicator across demographic groups (race, sex, "
        "education or population) and rank groups by annual rate of change. "
        "Age basis, unit and subgroup stay fixed across groups, so slopes are "
        "comparable."
    )
    left, right = st.columns([1, 3])
    with left:
        topics = unique_sorted(df, "topic")
        topic = st.selectbox("Topic", topics, key="tg_topic")
        inds = unique_sorted(df[df["topic"] == topic], "Indicator")
        indicator = st.selectbox("Indicator", inds, key="tg_indicator")
        sub = df[df["Indicator"] == indicator]
        unit = st.selectbox("Unit", _freq_options(sub, "Unit"), key="tg_unit")
        sub = sub[sub["Unit"].astype(str) == unit]
        strats = _freq_options(
            sub, "Other Stratification", prefer=["Not Specified", "Not Available"]
        )
        other_strat = None
        if len(strats) > 1:
            other_strat = st.selectbox("Clinical subgroup", strats, key="tg_strat")
        ages = _freq_options(sub, "Age", prefer=["Crude"])
        age = st.selectbox("Age basis", ages, key="tg_age")
        group_var = st.selectbox(
            "Group by", ["Race", "Sex", "Education", "Population"], key="tg_group"
        )
        max_groups = st.slider("Max groups shown", 2, 10, 6)

    with right:
        base = sub[sub["Age"].astype(str) == age]
        for col in ("Race", "Sex", "Education"):
            if col != group_var:
                vals = unique_sorted(base, col)
                default = vals[pick_default(vals, ["All"])] if vals else None
                if default:
                    base = base[base[col].astype(str) == default]
        groups = (
            base[group_var].value_counts().index.tolist()
        )  # ordered by record count
        groups = [g for g in groups if str(g) != "All"][:max_groups]

        if not groups:
            st.warning("No group-level strata available for this selection.")
            return

        fig = go.Figure()
        rows = []
        group_param = {
            "Race": "race", "Sex": "sex",
            "Education": "education", "Population": "population",
        }[group_var]
        for g in groups:
            s = build_series(
                df, indicator=indicator, other_strat=other_strat, unit=unit,
                age=age, **{group_param: g},
            )
            if s.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=s["Year"], y=s["Estimate"], mode="lines+markers", name=str(g),
                )
            )
            t = trend_statistics(s["Year"], s["Estimate"])
            if t:
                rows.append(
                    {
                        "Group": g, "Slope / yr": t["ols_slope"],
                        "p-value": t["ols_p"], "Direction": t["direction"],
                        "First": t["first_value"], "Latest": t["last_value"],
                        "Total change": t["total_change"],
                    }
                )
        if not fig.data:
            st.warning("No data found for the selected groups.")
            return
        fig.update_layout(
            title=f"{indicator} by {group_var}", xaxis_title="Year",
            yaxis_title="Estimate", template="plotly_white",
            hovermode="x unified", height=480,
        )
        st.plotly_chart(fig, width='stretch')

        if rows:
            res = pd.DataFrame(rows).sort_values("Slope / yr", ascending=False)
            st.dataframe(res, width='stretch', hide_index=True)
            bar = px.bar(
                res, x="Group", y="Slope / yr", color="Direction",
                color_discrete_map={
                    "Rising": "#d62728", "Falling": "#2ca02c",
                    "No significant trend": "#7f7f7f",
                },
                title="Annual change by group (OLS slope, percentage points or rate units per year)",
            )
            bar.update_layout(template="plotly_white", height=380)
            st.plotly_chart(bar, width='stretch')


def _tab_correlation_explorer(df: pd.DataFrame) -> None:
    st.subheader("Correlation Explorer")
    st.caption(
        "Pick two indicator series and see their scatter plot, OLS fit and "
        "Pearson / Spearman correlations on overlapping years. Both series "
        "must share a unit for the comparison to be meaningful - check the "
        "unit labels before interpretation."
    )
    c1, c2 = st.columns(2)
    with c1:
        cfg_a = series_controls(df, key_prefix="ce_a_", title="Series A")
    with c2:
        cfg_b = series_controls(df, key_prefix="ce_b_", title="Series B")

    a, b = cfg_a["series"], cfg_b["series"]
    if a.empty or b.empty:
        st.warning("One of the two series is empty - adjust the strata above.")
        return
    if cfg_a["unit"] != cfg_b["unit"]:
        st.error(
            f"Units differ ({cfg_a['unit']} vs {cfg_b['unit']}). The Estimate "
            "column mixes units, so only compare within one unit."
        )

    mat = indicator_matrix(
        {_series_label(cfg_a): a, _series_label(cfg_b): b}
    )
    if mat.shape[1] < 2:
        st.info(
            "Series A and B are identical (same indicator and strata). "
            "Choose two different indicators to compute a correlation."
        )
        return
    if mat.empty or mat.shape[0] < 3:
        st.warning("Fewer than 3 overlapping years - correlation not computed.")
        return
    col_a, col_b = mat.columns
    xa, xb = mat[col_a].to_numpy(), mat[col_b].to_numpy()
    r, p_r = stats.pearsonr(xa, xb)
    res = stats.spearmanr(xa, xb)
    rho, p_s = res.statistic, res.pvalue

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pearson r", f"{r:+.3f}", f"p = {fmt_p(p_r)}")
    m2.metric("Spearman rho", f"{rho:+.3f}", f"p = {fmt_p(p_s)}")
    m3.metric("Overlapping years", str(mat.shape[0]))
    m4.metric("Slope (B per A)", f"{stats.linregress(mat[col_a], mat[col_b]).slope:+.3f}")

    lr = stats.linregress(mat[col_a], mat[col_b])
    fig = px.scatter(
        mat.reset_index(), x=col_a, y=col_b, hover_name="Year",
        labels={col_a: f"{col_a} ({cfg_a['unit']})", col_b: f"{col_b} ({cfg_b['unit']})"},
        title="Series A vs Series B (each point = one year)",
    )
    xs = np.linspace(mat[col_a].min(), mat[col_a].max(), 50)
    fig.add_trace(
        go.Scatter(
            x=xs, y=lr.intercept + lr.slope * xs, mode="lines",
            name=f"OLS fit (R2 = {lr.rvalue**2:.2f})", line=dict(color="#d62728"),
        )
    )
    fig.update_layout(template="plotly_white", height=500)
    st.plotly_chart(fig, width='stretch')
    st.caption(
        "Note: both series share the same time axis, so a strong correlation "
        "can reflect a common trend (both rising over 25 years) rather than a "
        "causal link. Compare with the lagged cross-correlation tab and look "
        "at within-year variation."
    )


def _tab_correlation_matrix(df: pd.DataFrame) -> None:
    st.subheader("Correlation Matrix")
    st.caption(
        "Pick several indicator series (same unit, national, crude by default) "
        "and get a Pearson or Spearman correlation heatmap. Only years present "
        "in every selected series are used (NHANES indicators are biennial, "
        "hospital indicators end in 2022)."
    )
    left, right = st.columns([1, 3])
    with left:
        units = _freq_options(df, "Unit", prefer=["Percentage"])
        unit = st.selectbox(
            "Unit (all series must share it)", units, key="cm_unit"
        )
        ages = _freq_options(df, "Age", prefer=["Crude"])
        age = st.selectbox("Age basis", ages, key="cm_age")
        pops = _freq_options(df, "Population")
        population = st.selectbox("Population", pops, key="cm_pop")
        method = st.radio("Correlation method", ["Pearson", "Spearman"])

        pool = df[
            (df["Unit"] == unit)
            & (df["Age"].astype(str) == age)
            & (df["Population"].astype(str) == population)
        ]
        for col in ("Race", "Sex", "Education"):
            vals = unique_sorted(pool, col)
            if vals:
                default = vals[pick_default(vals, ["All"])]
                pool = pool[pool[col].astype(str) == default]

        candidates = []
        for ind in unique_sorted(pool, "Indicator"):
            sub = pool[pool["Indicator"] == ind]
            strats = unique_sorted(sub, "Other Stratification")
            chosen = (
                [s for s in strats if s in ("Not Specified", "Not Available")]
                or strats[:1]
            )
            for s in chosen[:1]:  # one series per indicator keeps the matrix readable
                candidates.append(f"{ind} | {s}")
        default_picks = candidates[:6]
        selected = st.multiselect(
            f"Indicator series ({len(candidates)} available)", candidates,
            default=default_picks, max_selections=12, key="cm_selected",
        )

    with right:
        if len(selected) < 2:
            st.info("Select at least two indicator series to build the matrix.")
            return
        series_dict = {}
        for label in selected:
            ind, strat = label.rsplit(" | ", 1)
            series_dict[label] = build_series(
                df, indicator=ind, other_strat=strat, unit=unit, age=age,
                race="All", sex="All", education="All", population=population,
            )
        mat = indicator_matrix(series_dict)
        if mat.shape[0] < 3:
            st.warning("Fewer than 3 overlapping years across the selection.")
            return
        pearson, spearman, pvals = correlation_matrices(mat)
        corr = pearson if method == "Pearson" else spearman

        # annotate each cell with its correlation and p-value star
        annot = corr.copy().astype(object)
        for i in corr.index:
            for j in corr.columns:
                v = corr.loc[i, j]
                if pd.isna(v):
                    annot.loc[i, j] = ""
                else:
                    annot.loc[i, j] = f"{v:.2f}{stars(pvals.loc[i, j])}"

    fig = px.imshow(
        corr,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title=f"{method} correlation across {mat.shape[0]} overlapping years "
            f"({int(mat.index.min())}-{int(mat.index.max())})",
    
)

    fig.update_traces(
        text=annot.values,
        texttemplate="%{text}",
        textfont=dict(size=12)
)
    fig.update_layout(template="plotly_white", height=600)
    st.plotly_chart(fig, width='stretch')
    st.caption("** p < 0.01, * p < 0.05. Diagonal is 1 by definition.")

    tab_m, tab_d = st.tabs(["Correlation table", "Aligned data"])
    with tab_m:
            show = corr.round(3).reset_index().rename(columns={"index": "Series"})
            st.dataframe(show, width='stretch', hide_index=True)
            st.download_button(
                "Download correlation matrix CSV",
                corr.round(4).to_csv().encode(), file_name="correlation_matrix.csv",
                mime="text/csv",
            )
    with tab_d:
            st.dataframe(mat.round(2), width='stretch')


def _tab_lagged_correlation(df: pd.DataFrame) -> None:
    st.subheader("Lagged Cross-Correlation")
    st.caption(
        "Does one indicator lead or lag another? Each bar is the Pearson "
        "correlation between series A and series B shifted by `lag` years. "
        "Positive lag = B leads A (B's value from `lag` years earlier is "
        "matched to A now)."
    )
    c1, c2 = st.columns(2)
    with c1:
        cfg_a = series_controls(df, key_prefix="lc_a_", title="Series A (response)")
    with c2:
        cfg_b = series_controls(df, key_prefix="lc_b_", title="Series B (possible driver)")
    max_lag = st.slider("Max lag (years)", 1, 8, 4)

    a, b = cfg_a["series"], cfg_b["series"]
    if a.empty or b.empty:
        st.warning("One of the two series is empty - adjust the strata above.")
        return

    s1 = a.set_index("Year")["Estimate"]
    s2 = b.set_index("Year")["Estimate"]
    lags = lagged_cross_correlation(s1, s2, max_lag=max_lag)
    best = lags.loc[lags["r"].abs().idxmax()]

    m1, m2, m3 = st.columns(3)
    m1.metric("Strongest |r|", f"{best['r']:+.3f}", f"at lag {int(best['lag']):+d} yrs")
    m2.metric("p-value at best lag", fmt_p(best["p_value"]))
    m3.metric("Overlap at lag 0", f"{int(lags.loc[lags['lag'] == 0, 'n_overlap'].iloc[0])} yrs")

    fig = px.bar(
        lags, x="lag", y="r", color="p_value",
        color_continuous_scale="RdBu_r", range_color=(0, 0.1),
        title="Pearson r by lag (|r| peaks away from 0 suggest a lead/lag relationship)",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    fig.update_layout(template="plotly_white", height=450)
    st.plotly_chart(fig, width='stretch')
    st.dataframe(lags.round(3), width='stretch', hide_index=True)


def render_page(df: pd.DataFrame | None = None) -> None:
    """Render the full Trends & Correlations page inside your app."""
    st.title("Trends & Correlations (2000-2024)")
    st.caption(
        "USDSS national diabetes indicators - trend statistics, era "
        "comparisons, indicator correlations and lead/lag analysis. Estimates "
        "are only compared within a single unit, and crude vs age-adjusted "
        "series are never mixed."
    )
    if df is None:
        df = _tc_load_data()

    tabs = st.tabs(
        [
            "Trend Explorer",
            "Trend Statistics",
            "Trend by Group",
            "Correlation Explorer",
            "Correlation Matrix",
            "Lagged Cross-Correlation",
        ]
    )
    with tabs[0]:
        _tab_trend_explorer(df)
    with tabs[1]:
        _tab_trend_statistics(df)
    with tabs[2]:
        _tab_trend_by_group(df)
    with tabs[3]:
        _tab_correlation_explorer(df)
    with tabs[4]:
        _tab_correlation_matrix(df)
    with tabs[5]:
        _tab_lagged_correlation(df)

st.set_page_config(
    page_title="US Diabetes Surveillance 2000-2024",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


PALETTE = ["#20808D", "#DA7101", "#A84B2F", "#BCE2E7", "#944454", "#6E522B"]
ACCENT = "#01696F"
DARK = "#0C4E54"
BG = "#F7F6F2"




CANDIDATE_PATHS = [
    "cleaned_Diabetes_Indicators.csv",                       
    os.path.expanduser(
        "cleaned_Diabetes_Indicators.csv"
    ),
]


def find_data_path() -> str | None:
    """Look for the cleaned CSV in the usual locations."""
    for p in CANDIDATE_PATHS:
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner="Loading dataset...")
def load_data() -> pd.DataFrame:
    """Load and lightly prepare the cleaned dataset."""
    path = find_data_path()
    if path is None:
        st.error(
            "cleaned_Diabetes_Indicators.csv not found. Place it next to "
            "this script, or use the file uploader in the sidebar."
        )
        st.stop()
    df = pd.read_csv(path, low_memory=False)
    df["Year"] = df["Year"].astype(int)
    return df


@st.cache_data(show_spinner="Loading raw dataset...")
def load_raw() -> pd.DataFrame:
    path = find_data_path().replace("cleaned_", "")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, low_memory=False)




def pct_subset(df: pd.DataFrame) -> pd.DataFrame:
    """The comparable subset: percentage-unit estimates only."""
    return df[df["Unit"] == "Percentage"]


def medication_trend(df: pd.DataFrame) -> pd.DataFrame:
    """medication use among adults with diabetes (crude, national)."""
    med = df[
        (df["topic"] == "Diabetes Medication Use")
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Crude")
        & (df["Population"] == "Adults with Diabetes Aged 18+ Years")
    ]
    return med.pivot_table(
        index="Year", columns="Other Stratification", values="Estimate"
    )


def amputation_trend(df: pd.DataFrame) -> pd.DataFrame:
    """amputation hospitalisations per 10,000 by level (crude, national)."""
    amp = df[
        (df["Indicator"] == "Hospitalization for Level of Amputation")
        & (df["Unit"] == "Rate per 10,000")
        & (df["Age"] == "Crude")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
    ]
    return amp.pivot_table(
        index="Year", columns="Other Stratification", values="Estimate"
    )


def mortality_trend(df: pd.DataFrame) -> pd.DataFrame:
    """diabetes mortality, two indicators (crude, national)."""
    mo = df[
        (df["topic"] == "Mortality")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Crude")
        & (df["Unit"] == "Rate per 100,000")
    ]
    return mo.pivot_table(index="Year", columns="Indicator", values="Estimate")


def esrd_trend(df: pd.DataFrame) -> pd.DataFrame:
    """ESRD per 100,000 (crude, national)."""
    es = df[
        (df["topic"] == "End-Stage Renal Disease (ESRD)")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Crude")
    ]
    return es.groupby("Year")["Estimate"].mean()


def mortality_by_race(df: pd.DataFrame) -> pd.DataFrame:
    """age-adjusted mortality by race, early vs recent."""
    mo = df[
        (df["topic"] == "Mortality")
        & (df["Race"] != "All")
        & (df["Unit"] == "Rate per 100,000")
        & (df["Age"] == "Age-Adjusted")
        & (df["Sex"] == "All")
    ]
    early = mo[mo["Year"] <= 2006].groupby("Race")["Estimate"].mean()
    recent = mo[mo["Year"] >= 2015].groupby("Race")["Estimate"].mean()
    out = pd.DataFrame({"2000-2006": early, "2015-2024": recent})
    return out.sort_values("2015-2024", ascending=False)


def race_mortality_anova(df: pd.DataFrame):
    """one-way ANOVA of recent mortality across race groups."""
    mo = df[
        (df["topic"] == "Mortality")
        & (df["Race"] != "All")
        & (df["Unit"] == "Rate per 100,000")
        & (df["Age"] == "Age-Adjusted")
        & (df["Sex"] == "All")
        & (df["Year"] >= 2015)
    ]
    groups = [g["Estimate"].values for _, g in mo.groupby("Race")]
    if len(groups) >= 3:
        return stats.f_oneway(*groups), mo.groupby("Race")["Estimate"].mean()
    return None, None


def race_topic_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """mean percentage estimates, topic x race (recent, age-adjusted)."""
    race = df[
        (df["Race"] != "All")
        & (df["Unit"] == "Percentage")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Age-Adjusted")
        & (df["Year"] >= 2012)
    ]
    h = race.pivot_table(
        index="topic", columns="Race", values="Estimate"
    ).round(1)
    return h.loc[h.mean(axis=1).sort_values(ascending=False).index]


def education_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """mean percentage estimates by education and topic."""
    ed = df[
        (df["Education"] != "All")
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Age"] == "Age-Adjusted")
    ]
    return (
        ed.pivot_table(
            index="topic", columns="Education", values="Estimate"
        )[["< High School", "High School", "> High School"]]
        .round(1)
        .dropna()
    )


def education_anova(df: pd.DataFrame, topic: str):
    """one-way ANOVA of an education-stratified topic."""
    ed = df[
        (df["Education"] != "All")
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Age"] == "Age-Adjusted")
        & (df["topic"] == topic)
    ]
    groups = [g["Estimate"].values for _, g in ed.groupby("Education")]
    if len(groups) >= 3:
        return stats.f_oneway(*groups)
    return None


def age_group_means(df: pd.DataFrame, indicator: str) -> pd.DataFrame:
    """mean estimates across adult age bands for one indicator."""
    age = df[
        (df["Age"].isin(["18-44", "45-64", "65-74", "75+"]))
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Indicator"] == indicator)
    ]
    return (
        age.groupby("Age")["Estimate"].mean()
        .reindex(["18-44", "45-64", "65-74", "75+"])
        .round(1)
    )


def vaccination_trend(df: pd.DataFrame) -> pd.DataFrame:
    """vaccination among adults with diabetes (crude, national)."""
    vac = df[
        df["Indicator"].isin(
            ["Influenza Vaccination in Last Year", "Received Pneumococcal Vaccination"]
        )
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Crude")
    ]
    return vac.pivot_table(index="Year", columns="Indicator", values="Estimate")


def vaccination_by_race(df: pd.DataFrame) -> pd.DataFrame:
    """recent vaccination coverage by race (age-adjusted)."""
    vacr = df[
        df["Indicator"].isin(
            ["Influenza Vaccination in Last Year", "Received Pneumococcal Vaccination"]
        )
        & (df["Unit"] == "Percentage")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Age-Adjusted")
        & (df["Year"] >= 2015)
        & (df["Race"] != "All")
    ]
    return vacr.pivot_table(
        index="Race", columns="Indicator", values="Estimate"
    ).round(1)


def risk_factor_trend(df: pd.DataFrame) -> pd.DataFrame:
    """modifiable risk factors among adults with diabetes."""
    out = {}
    specs = [
        ("Poor glycemic control (A1c > 9%)", "A1C", ["A1c >9.0"]),
        ("Severe obesity (BMI >= 40)", "Body Mass Index (BMI)", ["BMI >=40.0 kg/m2"]),
        (
            "Hypertension (SBP >=140 / DBP >=90)",
            "Blood Pressure (BP)",
            [
                "SBP 140-159 mm Hg or DBP 90-99 mm Hg",
                "SBP 160-180 mm Hg or DBP 100-120 mm",
                "SBP >180 mm Hg or DBP >120 mm Hg",
            ],
        ),
        (
            "High non-HDL cholesterol (>=220 mg/dL)",
            "Non-HDL Cholesterol",
            ["Non-HDL >=220 mg/dL"],
        ),
    ]
    for label, indicator, strata in specs:
        m = df[
            (df["Indicator"] == indicator)
            & (df["Other Stratification"].isin(strata))
            & (df["Race"] == "All")
            & (df["Sex"] == "All")
            & (df["Education"] == "All")
            & (df["Age"] == "Crude")
        ]
        out[label] = m.groupby("Year")["Estimate"].mean().round(1)
    return pd.DataFrame(out)


def with_vs_without(df: pd.DataFrame) -> pd.DataFrame:
    """Comparison - adults with vs without diabetes on matched topics."""
    ww = df[
        df["Population"].isin(
            ["Adults with Diabetes Aged 18+ Years", "Adults without Diabetes Aged 18+ Years"]
        )
        & (df["Unit"] == "Percentage")
        & (df["Race"] == "All")
        & (df["Sex"] == "All")
        & (df["Education"] == "All")
        & (df["Age"] == "Crude")
        & (df["Year"] >= 2015)
    ]
    h = ww.pivot_table(index="topic", columns="Population", values="Estimate")
    h.columns = ["With diabetes", "Without diabetes"]
    return h.dropna().round(1)





def kpi_row(items: list[tuple[str, str, str]]):
    """A row of metric cards: (label, value, delta)."""
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-size: 20px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta)



def line_chart(
    frame: pd.DataFrame,
    title: str,
    y_title: str,
    x_title: str = "Year",
) -> go.Figure:
    """Standard styled multi-series line chart."""
    fig = go.Figure()
    for i, col in enumerate(frame.columns):
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[col],
                name=str(col),
                mode="lines+markers",
                line=dict(color=PALETTE[i % len(PALETTE)], width=3),
                marker=dict(size=6),
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#28251D")),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=1.02, x=0),
        margin=dict(l=10, r=10, t=60, b=10),
        height=460,
    )
    return fig


def question_header(num: int, text: str):
    st.markdown(
        f"""
        <div style="background-color:{DARK}; color:white; padding:14px 18px;
                    border-radius:8px; margin-bottom:12px;">
            <div style="font-size:13px; letter-spacing:1px; font-weight:700;">
            <div style="font-size:16px; margin-top:4px;">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )





with st.sidebar:
    st.markdown(
        f"<h3 style='color:{DARK};'>US Diabetes<br/>Surveillance</h3>"
        f"<p style='color:#7A7974; font-size:13px;'>National indicators, "
        f"2000–2024</p>",
        unsafe_allow_html=True,
    )

    
    upload = st.file_uploader(
        "Load your cleaned CSV (optional)", type=["csv"]
    )
    if upload is not None:
        df = pd.read_csv(upload, low_memory=False)
        df["Year"] = df["Year"].astype(int)
        st.success("Loaded from upload")
    else:
        df = load_data()
        st.success(f"Loaded {len(df):,} records")

    st.markdown("---")
    st.markdown("**Dataset facts**")
    st.markdown(
        f"- Years: {df['Year'].min()}–{df['Year'].max()}\n"
        f"- Topics: {df['topic'].nunique()}\n"
        f"- Indicators: {df['Indicator'].nunique()}\n"
        f"- Records: {len(df):,}",
    )

    st.markdown("---")
    st.markdown(
        f"<p style='color:#7A7974; font-size:11px;'>Source: USDSS National "
        f"Diabetes Indicators (data.gov). ",
        unsafe_allow_html=True,
    )




tab_labels = [
    "Overview",
    "Data & Columns",
    "Treatment & Outcomes",
    "Disparities",
    "Education",
    "Age",
    "Preventive Care",
    "Risk Factors",
    "With vs Without",
    "Trends & Correlations",
    "Findings & Conclusions",
]
tabs = st.tabs(tab_labels)


with tabs[0]:
    st.title("US Diabetes Surveillance, 2000–2024")
    st.markdown(
        "An interactive presentation of the analysis of **35,427 cleaned records** "
        "from the U.S. Diabetes Surveillance System: 11 health topics, 36 indicators, "
        "25 years of national estimates."
    )

    kpi_row([
        ("Records", f"{len(df):,}", "after cleaning"),
        ("Years covered", "2000–2024", "25 years"),
        ("Health topics", str(df["topic"].nunique()), "11"),
        ("Indicators", str(df["Indicator"].nunique()), "36"),
    ])

    c1, c2 = st.columns(2)
    with c1:
        yc = df.groupby("Year").size()
        fig = px.bar(
            x=yc.index, y=yc.values,
            labels={"x": "Year", "y": "Number of records"},
            color_discrete_sequence=["#20808D"],
        )
        fig.update_layout(
            title="Records per year", template="plotly_white",
            showlegend=False, height=380, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, width="stretch")
    with c2:
        tc = df.groupby("topic").size().sort_values()
        fig = px.bar(
            x=tc.values, y=tc.index, orientation="h",
            labels={"x": "Number of records", "y": ""},
            color_discrete_sequence=["#4C9F70"],
        )
        fig.update_layout(
            title="Records per topic", template="plotly_white",
            showlegend=False, height=380, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown(
        "**Headline movements across the quarter-century** "
        "(national estimates for adults with diabetes):"
    )
    kpi_row([
        ("Influenza vaccination", "39%  →  50%", "+11 pts"),
        ("ESRD per 100,000", "352  →  243", "−31%"),
        ("Toe amputations /10,000", "1.7  →  2.6", "+53%"),
        ("A1c > 9% (poor control)", "14.5%  →  19.5%", "+5 pts"),
    ])

    st.info(
    
        "double-click the legend to isolate series, and use the mode bar to zoom."
    )
    st.markdown(
        "[Data source: data.gov – USDSS National Diabetes Indicators]"
        "(https://catalog.data.gov/dataset/usdss-national-other-diabetes-indicators-4261c)"
    )


with tabs[1]:
    st.header("Data & column-by-column profile")
    st.markdown(
        "The cleaned dataset has **21 columns** (16 raw + 5 engineered). "
        "The table below profiles the raw columns; the text summaries describe "
        "each column's analytical role."
    )

    with st.expander("Column profile table", expanded=True):
        raw = load_raw()
        if raw is not None:
            prof = pd.DataFrame({
                "dtype": raw.dtypes.astype(str),
                "unique": raw.nunique(),
                "missing": raw.isnull().sum(),
                "missing %": (raw.isnull().sum() / len(raw) * 100).round(1),
            })
            st.dataframe(prof, width="stretch")
        else:
            st.dataframe(df.dtypes.value_counts())

    c1, c2 = st.columns(2)
    with c1:
        raw = load_raw()
        if raw is not None:
            miss = (raw.isnull().sum() / len(raw) * 100)
            miss = miss[miss > 0].sort_values()
            fig = px.bar(
                x=miss.values, y=miss.index, orientation="h",
                labels={"x": "% of rows missing", "y": ""},
                color_discrete_sequence=["#DA7101"],
            )
            fig.update_layout(
                title="Missing values in the raw dataset (45,144 rows)",
                template="plotly_white", showlegend=False,
                height=360, margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig, width="stretch")
    with c2:
        pct = pct_subset(df)
        fig = px.histogram(
            pct, x="Estimate", nbins=50, color_discrete_sequence=["#20808D"],
            labels={"Estimate": "Estimate (%)"},
        )
        fig.update_layout(
            title="Distribution of estimates (percentage units)",
            template="plotly_white", showlegend=False,
            height=360, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Column notes")
    notes = {
        "Year": "Integer, 25 values (2000–2024), complete. Year_Category splits it "
                "into Early (2000–2009), Middle (2010–2017) and Recent (2018–2024).",
        "topic": "11 categories; complications-related topics holds half of all records.",
        "Indicator": "36 measures, from A1C to amputation hospitalisation.",
        "Unit": "11 units (percentage dominates at 47%). Estimates are only comparable "
                "within a unit — the key analytical constraint.",
        "Estimate / SE / Limits": "Point estimate, standard error and 95% confidence "
                                  "interval. 100% of estimates fall inside their intervals "
                                  "after cleaning.",
        "Population": "8 groups; adults with diabetes 18+ dominate (59%).",
        "Age": "Crude, Age-Adjusted, or age bands (18–44 … 75+). Never mix bases in "
               "one comparison.",
        "Race": "6 groups + All. The AI/AN group has only 100 records — least precise.",
        "Sex": "Male / Female / All, nearly balanced.",
        "Education": "3 levels + All; exists only for NHIS-sourced topics.",
        "Other Stratification": "44 clinical subgroups (medication type, amputation level, "
                                "glycaemic bands…) — powers the trend analyses.",
        "Engineered columns": "Age_Category, Sex_Category, Education_Category, "
                              "Population_Category, Year_Category — 1:1 re-encodings "
                              "for easier group comparison.",
    }
    for k, v in notes.items():
        st.markdown(f"**{k}** — {v}")

    with st.expander("Explore any single indicator"):
        ind = st.selectbox("Indicator", sorted(df["Indicator"].unique()))
        sub = df[df["Indicator"] == ind]
        st.markdown(
            f"- Unit(s): {', '.join(sub['Unit'].unique())}\n"
            f"- Populations: {', '.join(sub['Population'].unique()[:4])}\n"
            f"- Records: {len(sub):,}"
        )
        t = sub.groupby("Year")["Estimate"].mean()
        fig = px.line(
            x=t.index, y=t.values, labels={"x": "Year", "y": "Mean estimate"},
            color_discrete_sequence=["#20808D"],
        )
        fig.update_layout(
            title=f"Mean estimate over time — {ind}", template="plotly_white",
            showlegend=False, height=340, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.markdown("#### Guiding questions")
    st.markdown(
        "I formulated these questions as a guide to achieve the objective:\n\n"
        "1. How have diabetes management and complication outcomes changed among "
        "US adults with diabetes between 2000 and 2024?\n"
        "2. How do racial and ethnic disparities exist in diabetes outcomes?\n"
        "3. How does the education gradient vary across diabetes indicators?\n"
        "4. How does the burden of diabetes indicators vary across age groups?\n"
        "5. How do preventive care practices vary among different groups?\n"
        "6. What are the modifiable risk factors among adults with diabetes?"
    )


with tabs[2]:
    question_header(
        1,
        "How diabetes management and complication outcomes changed among "
        "US adults with diabetes between 2000 and 2024?",
    )

    kpi_row([
        ("Pills-only use", "53.0% → 55.6%", "+2.6 pts"),
        ("Insulin-only use", "21.5% → 11.5%", "−10 pts"),
        ("No medication", "13.5% → 14.6%", "flat"),
        ("Combination therapy", "12.1% → 18.4%", "+6.3 pts"),
    ])

    st.plotly_chart(
        line_chart(
            medication_trend(df),
            "Diabetes medication use among adults with diabetes",
            "Share of adults with diabetes (%)",
        ),
        width="stretch",
    )
    st.markdown(
        "Oral therapy dominates and combination therapy is growing — but roughly "
        "**one in seven adults with diabetes takes no medication**, a gap that has "
        "not moved in 25 years."
    )

    st.plotly_chart(
        line_chart(
            amputation_trend(df),
            "Amputation hospitalisations per 10,000 adults with diabetes, by level",
            "Hospitalisations per 10,000",
        ),
        width="stretch",
    )
    st.warning(
        "**The amputation mix shifted towards minor amputations.** Toe (1.7 to 2.6) "
        "and foot (0.6 to 2.1) amputations rose sharply while above-knee fell "
        "(0.8 to 0.6) — the signature of late-detected vascular disease."
    )

    mo = mortality_trend(df)
    es = esrd_trend(df)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            line_chart(
                mo, "Diabetes mortality over time", "Deaths per 100,000"
            ),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            line_chart(
                es.to_frame("ESRD"), "End-stage renal disease", "Cases per 100,000"
            ),
            width="stretch",
        )
    st.markdown(
        "Mortality was flat for two decades, spiked 20% in 2020–21 (COVID-19), "
        "and has not fully recovered. **ESRD fell from 352 to 243 per 100,000 — "
        "the clearest long-term win in the dataset.**"
    )


with tabs[3]:
    question_header(
        2, "How racial and ethnic disparities exist in diabetes outcomes"
    )

    mr = mortality_by_race(df)
    fig = go.Figure()
    for i, period in enumerate(mr.columns):
        fig.add_trace(
            go.Bar(
                x=mr.index, y=mr[period], name=period,
                marker_color=PALETTE[i] if i else "#9db8d2",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Age-adjusted diabetes mortality by race/ethnicity",
        yaxis_title="Deaths per 100,000", template="plotly_white",
        height=420, margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    anova, means = race_mortality_anova(df)
    if anova is not None:
        kpi_row([
            ("Highest mortality (2015–24)", "NH AI/AN · 127.2", "per 100,000"),
            ("Lowest mortality", "NH Asian/PI · 52.9", "per 100,000"),
            ("ANOVA", f"F = {anova.statistic:.1f}", f"p = {anova.pvalue:.4f}"),
        ])
    st.markdown(
        "Mortality is **2.4× higher** for American Indian/Alaska Native adults than "
        "for Asian/Pacific Islander adults. The Black–White gap (114.7 vs 67.0) is "
        "robust; the AI/AN figure rests on only 100 records."
    )

    h = race_topic_heatmap(df)
    fig = px.imshow(
        h.values, x=h.columns, y=h.index, text_auto=True,
        color_continuous_scale="Teal",
        labels=dict(x="Race/ethnicity", y="", color="Mean %"),
    )
    fig.update_layout(
        title="Mean percentage estimates by topic and race/ethnicity (2012–2024)",
        template="plotly_white", height=520, margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "prevalence is similar or lower for Black adults, mortality and "
        "amputation are far higher — pointing to **severity at access "
        "and quality of care**. Black adults face amputation rates of 2.33 per "
        "10,000 vs 0.34 for Asian/PI adults (2015–2022)."
    )


with tabs[4]:
    question_header(
        3, "education gradient in diabetes indicators"
    )

    edu = education_comparison(df)
    fig = go.Figure()
    for i, level in enumerate(edu.columns):
        fig.add_trace(
            go.Bar(
                x=edu.index, y=edu[level], name=level,
                marker_color=PALETTE[i],
            )
        )
    fig.update_layout(
        barmode="group",
        title="Mean percentage estimates by education level (age-adjusted)",
        yaxis_title="Mean estimate (%)", template="plotly_white",
        height=440, margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    test_results = []
    for topic in edu.index:
        a = education_anova(df, topic)
        if a is not None:
            test_results.append({
                "Topic": topic,
                "F statistic": round(a.statistic, 1),
                "p-value": f"{a.pvalue:.4f}",
                "Significant?": "Yes" if a.pvalue < 0.05 else "No",
            })
    if test_results:
        st.markdown("education differences by topic")
        st.dataframe(pd.DataFrame(test_results), width="stretch")

    st.success(
        "**The gradient is strongest for preventive care and disability.** "
        "Vaccination coverage rises monotonically with education "
        "(28.7% to 32.1% to 36.9%; p < 0.001), and disability falls "
        "(19.1% to 14.9% to 12.2%; p < 0.001). Measured physiological risk factors "
        "(BMI, BP, A1C) show **no** significant education differences — the "
        "gradient is in consequences, not exposures."
    )


with tabs[5]:
    question_header(
        4, "How the burden of diabetes indicators vary across age groups"
    )

    for indicator in [
        "Prevalence of Cardiovascular Disease",
        "Visual Impairment",
    ]:
        t = age_group_means(df, indicator)
        if t.empty:
            continue
        fig = px.bar(
            x=t.index, y=t.values, labels={"x": "Age band", "y": "Estimate (%)"},
            color=t.values, color_continuous_scale="Teal",
        )
        fig.update_layout(
            title=f"{indicator} by age band (adults with diabetes)",
            template="plotly_white", showlegend=False,
            height=360, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown(
        "Complication burden rises steeply with age: **CVD prevalence reaches "
        "31.7% at 75+** (roughly one in three) and visual impairment roughly "
        "doubles from the youngest (12.5%) to the oldest (22.9%) adult band. "
        "Note that CVD prevalence is only published for the 35+ population "
    )


with tabs[6]:
    question_header(
        5, "preventive care practices and groups"
    )

    vac = vaccination_trend(df)
    vac.columns = [c.replace(" in Last Year", "") for c in vac.columns]
    st.plotly_chart(
        line_chart(
            vac,
            "Vaccination among adults with diabetes, 2000–2023",
            "Share of adults with diabetes (%)",
        ),
        width="stretch",
    )

    vr = vaccination_by_race(df)
    vr.columns = [c.replace(" in Last Year", "") for c in vr.columns]
    fig = go.Figure()
    for i, col in enumerate(vr.columns):
        fig.add_trace(
            go.Bar(
                x=vr.index, y=vr[col], name=col, marker_color=PALETTE[i],
            )
        )
    fig.update_layout(
        barmode="group",
        title="Vaccination coverage by race/ethnicity (2015–2024, age-adjusted)",
        yaxis_title="Mean coverage (%)", template="plotly_white",
        height=420, margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    kpi_row([
        ("Influenza vaccination", "39% to 50%", "+11 pts"),
        ("Pneumococcal vaccination", "26% to 36%", "+10 pts"),
        ("Largest coverage gap", "Black adults", "−9 pts vs best"),
    ])
    st.markdown(
        "Coverage improved substantially but remains far below targets: about "
        "**half of adults with diabetes are still unvaccinated against influenza**. "
        "Black and Hispanic adults trail the best-covered groups by 6–10 points, "
    )


with tabs[7]:
    question_header(
        6, "modifiable risk factors among adults with diabetes"
    )



    rf = risk_factor_trend(df)
    st.plotly_chart(
        line_chart(
            rf, "Modifiable risk factors among adults with diabetes",
            "Share of adults with diabetes (%)",
        ),
        width="stretch",
    )

    kpi_row([
        ("High non-HDL cholesterol", "7.5% to 3.6%", "−52%"),
        ("Severe obesity (BMI > 40)", "9.2% to 13.7%", "+49%"),
        ("Hypertension", "10% to 8.5%", "roughly flat"),
        ("A1c > 9%", "13% to 19.5%", "20yr high"),
    ])
    st.error(
        "**Risk-factor control is diverging.** Cholesterol management is a clear "
        "success, but severe obesity keeps rising and poor glycaemic "
        "control jumped to a 20-year high in 2023 — coinciding with post-pandemic "
        "disruption of routine care."
    )


with tabs[8]:
    st.header("Adults with vs without diabetes")
    ww = with_vs_without(df)
    fig = go.Figure()
    for i, col in enumerate(ww.columns):
        fig.add_trace(
            go.Bar(
                x=ww.index, y=ww[col], name=col, orientation="v",
                marker_color=PALETTE[0] if i == 0 else "#b8b8b8",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Matched topics: adults with vs without diabetes (2015–2024)",
        yaxis_title="Mean estimate (%)", template="plotly_white",
        height=420, margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Adults with diabetes are reached more often by care (vaccination 57.7% vs "
        "32.7%) yet carry a higher mental-health burden (22.2% vs 17.6%). The "
        "with/without dimension is sparse (1,441 records) and unavailable for "
        "complications."
    )


with tabs[9]:
    render_page(df)
with tabs[10]:
    st.header("Key findings, limitations, recommendations and conclusion")

    st.subheader("Ten key findings")
    findings = [
        ("1", "Medication management has intensified, not expanded — untreated share "
               "stuck at 14%."),
        ("2", "The amputation mix shifted sharply towards distal (minor) amputations."),
        ("3", "Mortality improvements stalled; the pandemic reversed them (20% spike)."),
        ("4", "ESRD incidence fell by roughly a third — the clearest long-term win."),
        ("5", "Racial disparities in mortality are large and significant "
               "(AI/AN 127 vs Asian/PI 53 per 100,000)."),
        ("6", "Amputation risk for Black adults is 7× that of Asian/PI adults."),
        ("7", "Education gradients run through outcomes but not physiology."),
        ("8", "Complication burden rises steeply with age (CVD 31.7% at 75+)."),
        ("9", "Vaccination improved but remains below target and uneven."),
        ("10", "Risk-factor control is diverging: cholesterol better, obesity and "
                "glycaemic control worse."),
    ]
    for tag, text in findings:
        st.markdown(f"**{tag}.** {text}")

    st.subheader("Limitations")
    for lim in [
        "Record means are not population-weighted national statistics; indicator-level charts are the stronger evidence.",
        "Units and statistical bases (crude vs age-adjusted) must never be mixed — filters here prevent it.",
        "Sparse subgroups (AI/AN: 100 records) carry wide uncertainty.",
        "Missingness is structural (education only for NHIS topics; NHANES biennial).",
        "21.5% of rows were dropped in cleaning; suppression may under-represent small high-risk groups.",
        "Observational data — no causal inference; no income/insurance/geography covariates.",
        "Definition drift over 25 years; recent years are provisional.",
    ]:
        st.markdown(f"- {lim}")

    st.subheader("Recommendations")
    for rec in [
        "Target foot screening and early vascular referral in primary care.",
        "Close the untreated gap (14% take no medication).",
        "Make vaccination equity an explicit campaign goal.",
        "Rebuild post-pandemic glycaemic control (A1c catch-up).",
        "Integrate weight management into standard diabetes care.",
        "Model outcomes with the provided confidence intervals instead of record means.",
        "Join external covariates (poverty, insurance, rurality) to decompose the disparities.",
    ]:
        st.markdown(f"- {rec}")

    st.subheader("Conclusion")
    st.markdown(
        "Twenty-five years of surveillance describe a system that keeps people with "
        "diabetes alive and away from dialysis, but does not stop the disease "
        "progressing in their limbs, hearts and eyes. The burdens are not evenly "
        "shared. The agenda is clear: **find the untreated, screen feet early, "
        "close vaccination gaps, and rebuild routine care.**"
    )

    st.markdown("---")
    st.caption(
        "Data: USDSS National Diabetes Indicators (data.gov) · Analysis of "
        "cleaned_Diabetes_Indicators.csv "
    )
