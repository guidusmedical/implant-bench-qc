"""Can the measurement system tell parts apart? Crossed gauge R&R by ANOVA."""

import numpy as np
import pandas as pd
from scipy import stats


def gauge_rr(data: pd.DataFrame, part="part", operator="operator", value="value", alpha_pool=0.05) -> dict:
    """Variance components for a balanced study: every operator measures every
    part the same number of times. A part by operator interaction with p above
    alpha_pool is pooled into repeatability (0.05 is one common choice, 0.25 another)."""
    counts = data.groupby([part, operator])[value].count().unstack()
    if counts.isna().any().any() or counts.nunique().nunique() != 1 or counts.to_numpy().min() != counts.to_numpy().max():
        raise ValueError("Study must be balanced: every operator, every part, same number of trials")
    p, o, r = counts.shape[0], counts.shape[1], int(counts.iloc[0, 0])
    if min(p, o, r) < 2:
        raise ValueError("Need at least two parts, operators and trials")
    y, grand = data[value], data[value].mean()
    ss_part = o * r * ((data.groupby(part)[value].mean() - grand) ** 2).sum()
    ss_oper = p * r * ((data.groupby(operator)[value].mean() - grand) ** 2).sum()
    ss_cell = r * ((data.groupby([part, operator])[value].mean() - grand) ** 2).sum()
    ss_int, ss_rep = ss_cell - ss_part - ss_oper, ((y - grand) ** 2).sum() - ss_cell
    df_int, df_rep = (p - 1) * (o - 1), p * o * (r - 1)
    ms_part, ms_oper = ss_part / (p - 1), ss_oper / (o - 1)
    ms_int, ms_rep = ss_int / df_int, ss_rep / df_rep
    p_int = float(stats.f.sf(ms_int / ms_rep, df_int, df_rep))

    if p_int > alpha_pool:
        repeat = (ss_int + ss_rep) / (df_int + df_rep)
        interaction, base = 0.0, repeat
    else:
        repeat, base = ms_rep, ms_int
        interaction = max(0.0, (ms_int - ms_rep) / r)
    oper = max(0.0, (ms_oper - base) / (p * r))
    parts = max(0.0, (ms_part - base) / (o * r))
    grr = repeat + oper + interaction
    total = grr + parts
    return {"p_interaction": p_int, "sd_repeatability": np.sqrt(repeat), "sd_reproducibility": np.sqrt(oper + interaction),
            "sd_gauge": np.sqrt(grr), "sd_part": np.sqrt(parts), "gauge_pct_of_study": 100 * np.sqrt(grr / total),
            "distinct_categories": int(np.sqrt(2) * np.sqrt(parts / grr))}
