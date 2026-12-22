"""All text for the Strategy Rules page, organized as data.

Each RULES entry is one rule that shapes a backtest. The list is in the order
the data passes through the rules. ``code`` is the dotted path of the function
that applies the rule, importable with dashboard/ on sys.path. A test checks
that each path exists, so a rename makes the test fail.

Numbers carry the dataset they come from:
- "course dataset" is the assignment dataset, which includes 2008. Source:
  docs/archive/mdd_reduction_log.md and docs/archive/progress.md.
- "live dataset" is the current panel. Source: the page 3 help text and the
  docstrings in dashboard/core.
"""

COURSE = "course dataset (assignment, includes 2008)"
LIVE = "live dataset"

RULES = [
    # --- Features ---
    {
        "title": "Reporting lag for fundamentals",
        "stage": "Features",
        "rule": "Each quarter's fundamentals get the date quarter-end + 2 months. "
                "The model cannot see them before that date.",
        "default": "2 months (`REPORTING_LAG_MONTHS = 2`)",
        "control": "None on page 3. Set in pipeline/config.py.",
        "why": "A 10-Q is public about 40 to 90 days after quarter-end. "
               "Data dated on the quarter-end month is look-ahead.",
        "effect": "Not measured as a separate run. It removes a look-ahead path.",
        "limits": "One lag for all companies. A company that files late can still "
                  "be early by some weeks. A company that files fast is late by some weeks.",
        "code": "pipeline.features.fundamental_features.compute_fundamental_features",
    },
    {
        "title": "Market cap of the same month",
        "stage": "Features",
        "rule": "The market cap of month m is the month-end price times the last share count that was "
                "public at that time. Size, turnover and the value ratios (bm, ep, cfp, sp) use it.",
        "default": "Always on",
        "control": "None on page 3. Built in the data pipeline.",
        "why": "Today's share count and today's market cap are not known in month m. "
               "They put later share issues, buybacks and dividends into the size of old months.",
        "effect": f"{LIVE.capitalize()} (HGB tier 2, OOS 2016-07, 124 months). "
                  "Rolling 60 months: Sharpe 0.70 to 0.73, or 0.78 to 0.70 with both caps. "
                  "Expanding, learning rate 0.02: Sharpe 0.98 to 0.82, or 0.99 to 0.72 with both caps.",
        "limits": "Yahoo has share counts from about October 2015 for most stocks. Before that, "
                  "size and turnover are empty. Yahoo has only about five quarters of statements, so "
                  "the value ratios are empty before 2025. Some old counts are wrong, for example "
                  "when a company took the ticker of a different company.",
        "code": "pipeline.features.shares.shares_on_price_basis",
    },
    {
        "title": "Lagged peer momentum features",
        "stage": "Features",
        "rule": "Group momentum features (sector, size group, value group, sector leader) "
                "use `.shift(1)`, so they use returns through month m−1 only.",
        "default": "Always on",
        "control": "None on page 3. Built in the data pipeline.",
        "why": "These features describe how other stocks moved. "
               "A shift of one month makes sure the value was known at the decision date.",
        "effect": "Not measured as a separate run. It removes a look-ahead path.",
        "limits": "Same-month group averages (for example `sector_ret_avg`, `ret_vs_sector`) "
                  "use month m `ret_1` without a shift. `ret_1` is the return over month m, "
                  "which is known at the month-end decision point.",
        "code": "pipeline.features.peer_features.compute_peer_features",
    },
    {
        "title": "Drop empty columns at each retrain",
        "stage": "Features",
        "rule": "At each retrain, a feature with zero variance in the training window "
                "(after NaN is filled with 0) is removed from the fit.",
        "default": "Always on",
        "control": "None on page 3.",
        "why": "Features are cross-sectionally standardized, so 0 means \"average\". "
               "An all-NaN column filled with 0 looks like real data that says \"average\" for every stock.",
        "effect": f"{LIVE.capitalize()} (HGB tier 2, OOS 2016-07): IC, return, Sharpe and worst month "
                  "do not change. HGB run time goes from 284s to 141s. "
                  "At the first Tier-1 retrain, 33 of 52 columns were empty. By 2026, 9 of 52 are empty "
                  "(the sue, revision and beat families have no data source).",
        "limits": "It removes only columns that are fully constant. A column that is mostly empty stays in.",
        "code": "core.backtest._informative_features",
    },
    {
        "title": "Composites average only existing columns",
        "stage": "Features",
        "rule": "A composite feature is the mean of the input columns that exist. "
                "A missing input is left out, not counted as 0.",
        "default": "Always on",
        "control": "None on page 3.",
        "why": "Before the fix, a missing column counted as zero and made the composite weaker. "
               "For example, 3 real values and 2 zeros were averaged together.",
        "effect": f"{COURSE.capitalize()}: this fix and the feature removals together moved HGB_500 "
                  "Sharpe 0.98 → 1.09 and max drawdown −51.7% → −46.0%. Lasso max drawdown got worse "
                  "(−50.0% → −56.7%).",
        "limits": "A composite with fewer inputs is noisier, but it has the same weight in the model.",
        "code": "features._get_existing",
    },
    # --- Model ---
    {
        "title": "Walk-forward training",
        "stage": "Model",
        "rule": "To predict month m, the model trains only on months strictly before m "
                "(`data[\"ym\"] < m`). It retrains every 12 months on an expanding window. OOS starts 2016-07.",
        "default": "Retrain every 12 months, expanding window, OOS start 2016-07",
        "control": "Page 3: \"Retrain Every (months)\", \"Window Type\", \"OOS Start\"",
        "why": "The panel jumps from 89 names to 468 names in 2016-07. "
               "Before that month, the universe is only today's survivors with a long price history.",
        "effect": "It prevents look-ahead in the model fit. "
                  "`test_no_lookahead` in tests/test_backtest.py checks that each fit sees only months before "
                  "the retrain month, for expanding and rolling windows.",
        "limits": "The universe is today's index members (survivors only).",
        "code": "core.backtest.run_walk_forward",
    },
    {
        "title": "Train on y_xs, score on y_raw",
        "stage": "Model",
        "rule": "The model fits on `y_xs` (the cross-sectionally standardized forward return). "
                "The backtest scores the picks on `y_raw` (the raw forward return).",
        "default": "Always on",
        "control": "None on page 3.",
        "why": "`y_xs` is comparable across market regimes, so it is a better fit target. "
               "`y_raw` is what the book would earn, so it is the right score.",
        "effect": "Not measured as a separate run.",
        "limits": "The model learns to rank stocks, not to forecast the market level. "
                  "Market direction is left to the cash gate.",
        "code": "core.backtest._fit_model",
    },
    # --- Universe filters ---
    {
        "title": "Index membership",
        "stage": "Universe filters",
        "rule": "Remove the months of a stock before it joined the index (`in_sp500` = 0). "
                "This applies to training and to predictions. "
                "A stock with an unknown join date is kept in all months.",
        "default": "Always on",
        "control": "None on page 3.",
        "why": "The panel holds today's index members for all past months. A stock that joined later "
               "was not a possible pick, and its high return is often the reason that it joined.",
        "effect": f"{LIVE.capitalize()} (S&P 500, HGB, score_weight, K=10, no caps, retrain every 6 months, "
                  "rolling 60 months, OOS 2016-07 to 2026-10): Sharpe 1.26 → 0.70, "
                  "return 60.5% → 28.8% a year, max drawdown −45.6% → −36.8%. "
                  "The market Sharpe in the same months is 0.95.",
        "limits": "Companies that left the index are still missing, so a survivorship bias remains. "
                  "A dataset built before this rule has no join dates, and the rule removes nothing. "
                  "The other live dataset results on this page were measured before this rule.",
        "code": "core.backtest.index_members",
    },
    {
        "title": "Idiosyncratic-volatility cap",
        "stage": "Universe filters",
        "rule": "Remove names with `ivol_xs` above the cap before selection. "
                "Names with no `ivol_xs` are kept.",
        "default": "On, cap +1.0",
        "control": "Page 3: checkbox \"Cap idiosyncratic volatility\" and slider \"Max ivol\"",
        "why": "Without the cap, the model holds the book at `ivol_xs` ≈ +2.6, with about 91% "
               "in the top two volatility deciles. A survivor-only universe is most wrong there, "
               "because the high-volatility names that went to zero are missing.",
        "effect": f"{LIVE.capitalize()}: Sharpe almost does not change. Return and drawdown fall by about half.",
        "limits": "It is a temporary fix. It makes the backtest less wrong, not right. "
                  "The real fix is a point-in-time universe.",
        "code": "core.portfolio._apply_ivol_cap",
    },
    {
        "title": "Breadth floor",
        "stage": "Universe filters",
        "rule": "After the ivol cap, a month with fewer than 2K names (long-only) or K + K_short "
                "names (long-short) is skipped. The next month builds the book again from cash.",
        "default": "Always on",
        "control": "None on page 3.",
        "why": "With too few names, the top K is not a selection. It is almost the full universe.",
        "effect": "Not measured as a separate run.",
        "limits": "A skipped month has no return in the series. The month after it buys the book from cash.",
        "code": "core.portfolio.build_portfolio_series",
    },
    # --- Selection ---
    {
        "title": "Low-volatility tilt",
        "stage": "Selection",
        "rule": "Ranking score = pred − vol_tilt × `vol_12m_xs`. "
                "This applies in every month (unconditional).",
        "default": "0.05",
        "control": "Page 3: slider \"Vol tilt\"",
        "why": "A small tilt moves only the most volatile names down the ranking. "
               "Most of the model's top picks stay in the book.",
        "effect": f"{COURSE.capitalize()}, K=10 (tilt 0 → 0.05): Sharpe 1.07 → 1.36, ann. vol 25.3% → 21.4%, "
                  "return 27.0% → 29.0%, max drawdown −59.5% → −36.2%.",
        "limits": "A tilt of 0.3 or more cuts return to about 12% "
                  f"({COURSE}).",
        "code": "core.portfolio._apply_vol_tilt",
    },
    {
        "title": "Top-K selection",
        "stage": "Selection",
        "rule": "Hold the K names with the highest tilted score, after the names that the hold rule keeps.",
        "default": "K = 10, long-only",
        "control": "Page 3: slider \"K (stocks)\" and selectbox \"Strategy\"",
        "why": "K=10 holds only the picks with the highest conviction.",
        "effect": f"{COURSE.capitalize()}, vol tilt 0.05, no cash gate: K=10 Sharpe 1.36, "
                  "max drawdown −36.2%. K=10 had a higher Sharpe than K=15, K=20 and K=30.",
        "limits": "Ten names is a concentrated book. Specific risk of one name has a large effect.",
        "code": "core.portfolio._select",
    },
    {
        "title": "Sector cap",
        "stage": "Selection",
        "rule": "Hold at most N names per sector. When a sector is full, skip it and take the next-best name. "
                "Unknown sectors are never blocked.",
        "default": "On, 4 names per sector",
        "control": "Page 3: checkbox \"Cap names per sector\" and slider \"Max names per sector\"",
        "why": "It stops one theme from filling the book.",
        "effect": f"{LIVE.capitalize()}, K=10, cap 4: worst month −30.9% → −20.2%, "
                  "Sharpe 1.26 → 1.40, no cost to return.",
        "limits": "It does not move the max drawdown, which is a path over many months. "
                  "If there are too few sectors, the book holds fewer than K names.",
        "code": "core.portfolio._select",
    },
    {
        "title": "Keep a stock while it stays in the top N",
        "stage": "Selection",
        "rule": "A stock of last month's book stays while it still ranks in the top N. New names fill the "
                "open places. Shorts use the same rule at the bottom. N is at most half of the universe. "
                "After a cash month the book is new.",
        "default": "On, top 50",
        "control": "Page 3: checkbox \"Keep a stock while it stays in the top N\" and slider "
                   "\"Keep while in the top\"",
        "why": "A stock that falls from rank 10 to rank 12 is still a good pick. "
               "To sell it costs money and gains little.",
        "effect": f"{LIVE.capitalize()} (HGB tier 2, retrain 6, OOS 2016-07, K=10, no caps), top 50 against "
                  "a new top 10 each month. "
                  "Equal weight, rolling 60 months: Sharpe 0.68 → 0.67, turnover 65% → 41% a month. "
                  "Equal weight, expanding, learning rate 0.02: Sharpe 0.81 → 0.92, turnover 53% → 32%. "
                  "Score weight: Sharpe 0.73 → 0.70 and 0.82 → 0.85. Turnover falls only about 5 to 7 points, "
                  "because the weights still change each month. "
                  "The Sharpe differences are small enough to be chance. The lower turnover is the reliable effect.",
        "limits": "With equal weight, the max drawdown was up to about 5 points deeper "
                  "(both caps, expanding: −25.5% → −30.6%).",
        "code": "core.portfolio._select",
    },
    # --- Weights ---
    {
        "title": "Weighting method",
        "stage": "Weights",
        "rule": "Five methods: equal_weight, score_weight, inverse_vol, erc, mvo "
                "(max weight 15%, optional turnover penalty). ERC and MVO estimate covariance "
                "on the last 60 months. MVO uses Ledoit-Wolf shrinkage.",
        "default": "equal_weight, covariance window 60 months",
        "control": "Page 3: selectbox \"Construction Method\" (and \"MVO turnover penalty\" for mvo)",
        "why": "Equal weight was the best in the course tests. "
               "The 60-month window stops ERC and MVO from using more than ten years of data by 2026.",
        "effect": f"{COURSE.capitalize()}, K=10, vt 0.05: score weight Sharpe 1.05, max drawdown −54.7%. "
                  "Equal weight stayed the default.",
        "limits": "The 60-month window is an estimator fix, not drawdown protection. "
                  "A shorter window was tested as an early warning and rejected: it moved the 2026-06 book, "
                  "which lost 30.8%, only from the 10th to the 26th-33rd percentile of ex-ante risk.",
        "code": "core.portfolio._compute_weights",
    },
    # --- Cash gate ---
    {
        "title": "Market regime filter",
        "stage": "Cash gate",
        "rule": "If the sum of the last 6 monthly SPY returns, shifted one month "
                "(`rolling(6).sum().shift(1)`), is negative, the month's return is set to 0 (cash). "
                "If the sum is unknown (the first months, or a gap in the market data), the month is also cash. "
                "This gate uses momentum, not volatility.",
        "default": "6 months",
        "control": "Page 3: slider \"Regime lookback\" (0 turns it off)",
        "why": "It removes market exposure in bear markets.",
        "effect": f"{COURSE.capitalize()}, K=10, vt 0.05: Sharpe 1.36 → 1.48, return 29.0% → 25.8%, "
                  "vol 21.4% → 17.4%, max drawdown −36.2% → −27.6%.",
        "limits": "It sees the index only. It was on through June and July 2026, because SPY went up "
                  "while the book fell 31%. The first cash month pays the cost to sell the book. "
                  "The first month back pays the cost to buy it again.",
        "code": "core.portfolio.build_portfolio_series",
    },
    # --- Costs ---
    {
        "title": "Transaction costs",
        "stage": "Costs",
        "rule": "Net return = gross − 2 × one-way turnover × cost_bps / 10,000. "
                "A build from cash (the first month, after a skipped month, after a cash month) "
                "has one-way turnover 0.5 × gross exposure: 0.5 long-only, 1.0 long-short.",
        "default": "10 bps one way",
        "control": "Page 3: slider \"Transaction cost (bps, one way)\"",
        "why": "A backtest without costs shows a return that no one can earn.",
        "effect": "Page 4 shows the Sharpe at other cost levels with the same rule.",
        "limits": "One flat cost. No market impact. No borrow cost for shorts.",
        "code": "core.portfolio.net_returns_at_cost",
    },
]

CHECKS = [
    {
        "title": "Bootstrap Sharpe interval",
        "what": "A moving-block bootstrap gives a confidence interval for the annual Sharpe ratio.",
        "code": "core.diagnostics.bootstrap_sharpe_ci",
    },
    {
        "title": "Bootstrap alpha interval",
        "what": "A moving-block bootstrap gives a confidence interval for the annual FF5 alpha. "
                "Returns and factors are sampled together, so autocorrelation makes the interval wider.",
        "code": "core.diagnostics.bootstrap_alpha_ci",
    },
    {
        "title": "Probabilistic Sharpe ratio",
        "what": "The probability that the true Sharpe is above a benchmark, with a correction "
                "for sample size and non-normal returns.",
        "code": "core.diagnostics.probabilistic_sharpe_ratio",
    },
    {
        "title": "Deflated Sharpe ratio",
        "what": "The probabilistic Sharpe against the best Sharpe that many trials with no skill would give. "
                "More trials make the bar higher.",
        "code": "core.diagnostics.deflated_sharpe_ratio",
    },
    {
        "title": "Probability of backtest overfitting",
        "what": "CSCV: how often the in-sample best config is at or below the out-of-sample median. "
                "A value above 0.5 means selection is likely overfitting.",
        "code": "core.diagnostics.probability_of_backtest_overfitting",
    },
    {
        "title": "Multiple-testing hurdle",
        "what": "The Bonferroni critical t-value for the number of trials. "
                "With many trials, 1.96 is too low a bar.",
        "code": "core.diagnostics.multiple_testing_hurdle",
    },
    {
        "title": "Effective bets",
        "what": "The number of independent bets in the book each month. "
                "It shows concentration risk that the regime filter cannot see.",
        "code": "core.diagnostics.effective_bets",
    },
    {
        "title": "Survivorship premium",
        "what": "The return of holding every index member in the panel, against the market. "
                "It is a floor on the survivorship bias, not an exact value.",
        "code": "core.diagnostics.survivorship_premium",
    },
]

TRIED_AND_REMOVED = [
    {
        "title": "Sector caps alone (assignment, K=30)",
        "what": "A cap of 5 or 8 names per sector, as the only drawdown fix.",
        "result": f"{COURSE.capitalize()}: very small drawdown gain.",
        "why_dropped": "The 2008 drawdown was market-wide, not in one sector. "
                       f"The sector cap came back later as a selection rule on the {LIVE}, for the worst month.",
    },
    {
        "title": "Conditional vol tilt (go defensive in high volatility)",
        "what": "Apply the tilt only when trailing 3-month SPY volatility (annualized) is above a threshold.",
        "result": f"{COURSE.capitalize()}: best was tilt 0.3, threshold 18%: Sharpe 1.15, max drawdown −35.8%. "
                  "Thresholds of 20% and 25% failed the −40% drawdown limit.",
        "why_dropped": "The unconditional tilt of 0.05 had a higher Sharpe (1.20). "
                       "The conditional tilt is not in the current code.",
    },
    {
        "title": "Strong unconditional tilt (0.3 to 0.8)",
        "what": "A large vol penalty in every month.",
        "result": f"{COURSE.capitalize()}: the drawdown passed the limit, but return fell from 24.2% to about 12%.",
        "why_dropped": "Too much return lost.",
    },
    {
        "title": "Regime filter without .shift(1)",
        "what": "A look-ahead bug found on the course dataset: the gate used month m's own SPY return "
                "to decide month m. In the live panel the return is for month m+1, so there the shift "
                "is one extra month of safety lag, not a look-ahead fix.",
        "result": f"{COURSE.capitalize()}: Sharpe 1.53 was not valid. After the fix, 4-month lookback "
                  "Sharpe 1.41. A new sweep found 6 months: Sharpe 1.48.",
        "why_dropped": "Look-ahead. The fixed gate is in use now.",
    },
    {
        "title": "Removed features",
        "what": "mom_vs_sector and mom_vs_industry (mixed horizons, no clear meaning), "
                "size_x_mom (duplicate of mom_x_size_xs), strev_x_quality (likely noise).",
        "result": f"{COURSE.capitalize()}: removed together with the composite fix.",
        "why_dropped": "Less noise for the model to overfit.",
    },
    {
        "title": "Feature selection (top 20, 30, 50, 70 features)",
        "what": "Train only on the most important features.",
        "result": f"{COURSE.capitalize()}: Sharpe 1.11 to 1.33, against 1.36 for the full set.",
        "why_dropped": "Every subset was worse than the full set.",
    },
    {
        "title": "MAXSER weighting",
        "what": "Maximum Sharpe by regression, tested in the assignment.",
        "result": f"{COURSE.capitalize()}: at K=10 it fell back to equal weight.",
        "why_dropped": "No gain over equal weight. It is not one of the five methods.",
    },
    {
        "title": "Shorter covariance window as a drawdown warning",
        "what": "A short window for ex-ante risk, to warn before a large loss.",
        "result": f"{LIVE.capitalize()}: the 2026-06 book, which lost 30.8%, moved only from the 10th "
                  "to the 26th-33rd percentile of ex-ante risk.",
        "why_dropped": "It does not forecast the loss. Effective bets flagged the 2026-06 book, but its "
                       "docstring calls it a check, not a forecast.",
    },
]
