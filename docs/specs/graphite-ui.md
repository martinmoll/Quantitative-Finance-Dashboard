# Spec: Graphite UI overhaul

Status: approved by the project owner. O1–O5 answered on 2026-12-18.
Date: 2026-12-18.

## 1. Goal

Change the look of every dashboard page to a terminal style ("Graphite").
Keep every chart, table, control and function that the pages have now.
Change the UI only. Do not change `core/`, `pipeline/` or any number that a page shows.

## 2. Decisions (settled)

The owner accepted these answers (Q1–Q8). Do not change them without the owner.

| # | Decision |
|---|----------|
| Q1 | Close the Ledger issues #13–#24 as "not planned", with a comment. Page 4 moves from Ledger to Graphite. |
| Q2 | One `GRAPHITE` token dict and one CSS block in `components/theme.py`. One Plotly template, `"graphite"`. Delete `COLORS`, `LEDGER`, `"alpha"` and `"ledger"` last. PR order: theme and shell, then one PR per page, then cleanup. |
| Q3 | Keyboard keys are **Alt+0 … Alt+9**, set with `st.button(shortcut=...)`. The design canvas shows F0–F9. That is wrong. Do not use F-keys. |
| Q4 | Hide the Streamlit page list. Show a key row and a command line on every page. Put the dataset selector in a top status bar. Remove the sidebar. |
| Q5 | The command line accepts page codes only. It does no actions. |
| Q6 | A status bar on every page. A "Rules in force" right rail on pages 3, 4 and 5 only. |
| Q7 | Base text 13 px. Figures in mono with tabular numbers. Plotly charts about 25% shorter. Panel lines 1 px. Gaps 6 px. Keep tabs and controls. |
| Q8 | Each page PR must have: an AppTest that runs with no exception; a browser check that text contrast is 4.5:1 or more on every tab; the full test suite passing. |

## 3. Facts verified on Streamlit 1.58.0

These were tested in a small app in headless Chromium on Linux, on 2026-12-18.

1. `st.button(..., shortcut="alt+4")` is accepted. Pressing Alt+4 clicks the button. `st.switch_page` then opens the page.
2. `st.navigation(pages, position="hidden")` hides the page list. No sidebar is drawn.
3. With `st.navigation`, the entry script runs on every page. Widgets that the entry script draws (status bar, command line, key row) show on every page. They also show when a page URL is opened directly. Exception (found in T2, now gone): while a folder `dashboard/pages/` existed, Streamlit started in its old pages-folder mode. If the first request after the server started was a page URL, not `/`, that page ran alone, with the old sidebar and no shell. The page files are now in `dashboard/views/`. There is no `pages/` folder, so `st.navigation` is the only mode.
4. URL paths stay the same. `views/4_Backtest_Results.py` is served at `/Backtest_Results`, as before the rename.
5. A command line made with `st.text_input(on_change=...)` works. The callback reads the code, clears the input, and stores the target page. The main script then calls `st.switch_page`.

Not tested:

- Windows and macOS browsers. The owner uses Windows.
- Firefox. On Linux, Firefox uses Alt+1…9 to change tabs, so the page may not get the key.
- macOS. Option+digit types a special character. It is not known whether the shortcut still fires.

## 4. Architecture change: `app.py` becomes the shell

### 4.1 Why

Now, `app.py` loads the dataset and draws the dataset selector. Streamlit runs `app.py` only on the home page. Other pages read `st.session_state.df`. If you open a page URL directly, `df` is `None` and the page shows its empty state.

Q4 puts the dataset selector on every page. To do this, the code that loads data must run on every page. `st.navigation` does this (fact 3). This also fixes the direct-URL problem.

Correction: an earlier message said that `app.py` need not change. That was true only for hiding the page list. It is not true for a dataset selector on every page.

### 4.2 New layout of `dashboard/app.py`

In this order:

1. `st.set_page_config(layout="wide", initial_sidebar_state="collapsed")`.
2. `pg = st.navigation(PAGES, position="hidden")`. It comes first, because the shell needs the current page title.
3. `open_shell()`: the shell's own scoped CSS (not `inject_graphite_theme()`, so the shell looks Graphite on pages that are still navy), the pending region, and the status-bar columns.
4. Load data. Keep the current logic. The dataset selector goes in a status-bar column. `build_returns_history` moves into the cached `_load_all_data`.
5. `finish_shell()`: status-bar figures, key row, command line.
6. `pg.run()`.

`st.switch_page` clears all widget state. So app.py keeps the dataset choice in `_region_choice`, a non-widget key, and `open_shell()` gives it back to the selector after a page change.

Move the current home-page body (header, "Start here" panel, "Last run" panel) to a new file `dashboard/home.py`. Register it as the default page. Do not put it in `views/`.

### 4.3 Page registry

One list in a new module `components/shell.py`. Each entry has: key digit, code, title, file.

| Key | Code | Page file |
|-----|------|-----------|
| — | `HOME` | `home.py` |
| Alt+0 | `PIPE` | `views/0_Data_Pipeline.py` |
| Alt+1 | `DATA` | `views/1_Data_Explorer.py` |
| Alt+2 | `FACT` | `views/2_Factor_Analysis.py` |
| Alt+3 | `LAB` | `views/3_Alpha_Model_Lab.py` |
| Alt+4 | `BT` | `views/4_Backtest_Results.py` |
| Alt+5 | `PORT` | `views/5_Portfolio_Construction.py` |
| Alt+6 | `MON` | `views/6_Monitoring.py` |
| Alt+7 | `VAR` | `views/7_VaR_Tail_Risk.py` |
| Alt+8 | `THRY` | `views/8_Theory_Methods.py` |
| Alt+9 | `RULE` | `views/9_Strategy_Rules.py` |

The command line also accepts the digit alone (`4` opens `BT`). Codes are not case-sensitive. An unknown code shows one line of error text in the command line area. It does not raise an exception.

The owner accepted these codes (O2).

### 4.4 Shell parts

**Status bar** (top, one line, full width):
- Left: app name "RMBI ALPHA", then the current page code and title.
- Middle: dataset selector (moved from the sidebar, same `key="active_region"`), stock count, month count, date range. These are the three chips that `app.py` draws now.
- Right: last-run summary if a backtest exists: model name, Sharpe, max drawdown. Otherwise "NO RUN".

**Key row** (below the status bar): ten buttons, `0 PIPE` … `9 RULE`, each with its Alt shortcut. The current page is drawn as active. Keep the stage marks from `render_workflow_status`: a page whose data is ready shows a small check mark. The key row replaces the round-dot stepper (O3).

**Command line** (in the key row, right end): one text input, label hidden, placeholder `CODE <GO>`.

**Rules in force rail** (pages 3, 4, 5 only): a narrow right column. It lists the settings of the current run from `st.session_state.backtest_params`: model, features tier, window type and length, retrain frequency, K and K short, construction method, vol tilt, regime lookback, max ivol, max per sector, cost in bps. If there is no run, it says "NO RUN". It shows run settings only. It does not show text from the password-gated Strategy Rules page (O4).

### 4.5 Sidebar controls that must move

The sidebar is removed. These controls move into a control strip at the top of their page. Keep the widget type, label, options, default and session-state key of each control.

| Page | Controls now in the sidebar |
|------|-----------------------------|
| `app.py` | Dataset selector → status bar. Title and stepper → removed (replaced by the status bar and key row). |
| 2 Factor Analysis | Filter by sector; stock (permno). |
| 4 Backtest Results | Display from; starting value; cash flow per period; currency mode; the USDNOK fetch warning. |
| 5 Portfolio Construction | Methods to compare. Also change the text "Select at least 2 methods in the sidebar" to name the new place. |
| 6 Monitoring | View config. |
| 7 VaR & Tail Risk | View config; confidence level; rolling window; Monte Carlo simulations. |
| 8 Theory & Methods | Contents links → a row of anchor links at the top of the page. |

## 5. Design tokens

The owner chose these values for T1 (O1). They are not copied from the Graphite canvas. Each text colour was checked against the three background colours. All ratios are 4.5:1 or more.

| Token | Value | Lowest contrast (on `raised`) |
|-------|-------|-------------------------------|
| `canvas` | `#121417` | — |
| `panel` | `#1A1D22` | — |
| `raised` | `#23272E` | — |
| `line` | `#2E333B` | (lines, not text) |
| `grid` | `#22262C` | (chart grid, not text) |
| `text` | `#E8EAED` | 12.44 |
| `text_secondary` | `#A3AAB5` | 6.41 |
| `text_muted` | `#8A919C` | 4.72 |
| `accent` (amber, keys and active state) | `#F5A623` | 7.39 |
| `info` (strategy line) | `#5CB8F0` | 6.83 |
| `benchmark` (SPY line) | `#B7BDC7` | 7.93 |
| `positive` | `#3DCC85` | 7.26 |
| `negative` | `#FF6B66` | 5.39 |
| `warning` | `#E8C547` | 8.93 |

Text on an amber fill (active key) is `canvas` `#121417`: 9.10:1.

Fonts: keep IBM Plex Mono and IBM Plex Sans. `theme.py` loads them now. Figures, codes, keys and tables use Plex Mono with `font-variant-numeric: tabular-nums`. Labels and body text use Plex Sans.

Sizes (Q7): base text 13 px; panel border 1 px `line`; corner radius 2 px; gap between panels 6 px; Plotly default height 300 px (now 400 px). Where a page sets its own chart height, multiply it by 0.75 and round to 10 px.

`.streamlit/config.toml` `[theme]`: set `backgroundColor`, `secondaryBackgroundColor`, `textColor` and `primaryColor` to `canvas`, `panel`, `text` and `accent`. Keep `base = "dark"` and `toolbarMode = "minimal"`.

## 6. Plotly template `"graphite"`

Register it in `theme.py` at import, as `"alpha"` is now.
- `paper_bgcolor` and `plot_bgcolor`: `panel`.
- Font: Plex Mono, 11 px, `text_secondary`.
- Grid: `grid`. Zero line and axis line: `line`.
- Colour order: `info`, `benchmark`, `accent`, `positive`, `#A78BFA`, `#2DD4BF`.
- Legend: horizontal, above the plot, left aligned.
- Hover label: `raised` fill, `line` border, Plex Mono, `text`.
- Margins: t=28, b=32, l=48, r=12.

`base_layout()` keeps its signature. Only its default height and template change.

Pinned-config colours (`PIN_COLORS`) stay as they are. They must still be different from `info` and `benchmark`.

## 7. Tickets

Each ticket is one PR to `main`. Do them in this order.

- **T0. Close the Ledger issues.** Close #13–#24 as "not planned". Comment: "Replaced by the Graphite overhaul. See docs/specs/graphite-ui.md." No code.
- **T1. Theme (add only).** Add `GRAPHITE`, the CSS block, `inject_graphite_theme()` and the `"graphite"` template to `theme.py`. Do not change `base_layout()`, `config.toml`, the old themes or any page. Each page ticket asks for the `"graphite"` template and the shorter height on its own charts. Tests: the template has the spec values; every text colour has contrast 4.5:1 or more on `canvas`, `panel` and `raised`; the CSS uses only `GRAPHITE` colours; the `"alpha"` template is not changed.
- **T2. Shell.** `components/shell.py` (page registry, status bar, key row, command line). The rail moves to the page 3 ticket, its first user. Change `app.py` to the layout in 4.2. Move the home body to `home.py`. Tests: AppTest of `app.py` with no exception; an unknown command code gives the error line and no exception; a known code switches the page; the dataset selector is in the status bar; existing page AppTests still pass.
- **T3–T12. One page each**, in this order: home, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. For each page: change it to Graphite tokens and the `"graphite"` template; move its sidebar controls (4.5); add the rail on pages 3, 4, 5. Meet Q8. Page 4 and page 9 move from `LEDGER` to `GRAPHITE`. On page 4, keep the HTML Compare table (a test needs it).
- **T13. Cleanup.** Change the `base_layout()` default to template `"graphite"` and height 300. Change `config.toml` `[theme]` as in section 5. Delete `COLORS`, `LEDGER`, `inject_theme`, `inject_ledger_theme`, the `"alpha"` and `"ledger"` templates, `render_workflow_status` if no caller is left, and the old fonts link for Instrument Sans and DM Mono. `grep` must find no reference to them. Full suite passes.

Shared components that pages call (`charts.py`, `metrics.py`, `workflow.py`, `interpretations.py`, `theory.py`) change in the ticket of the first page that needs the change. Until T13, they must still work for pages that are not changed yet.

## 8. Acceptance for the whole overhaul

1. Every page opens from its key, its code and its URL, with no exception.
2. No page shows a sidebar or the Streamlit page list.
3. Every chart, table and control that existed before still exists. Its numbers do not change.
4. Text contrast is 4.5:1 or more on every tab of every page.
5. The full test suite passes.
6. `grep` finds no reference to `COLORS`, `LEDGER`, `"alpha"` or `"ledger"`.

## 9. Not in scope

- Actions in the command line (for example, "run backtest").
- Changes to models, features, backtest logic or data sources.
- A light theme.
- New charts or new metrics.

## 10. Answers from the owner (2026-12-18)

- **O1. Token values.** Use the values in section 5.
- **O2. Page codes.** Use the codes in 4.3. Home has no Alt key. Open it with `HOME` or by clicking the app name.
- **O3. Stepper.** Remove the round-dot stepper. The key row replaces it and keeps its check marks.
- **O4. Rail content.** The rail shows run settings only. It shows no text from the gated Strategy Rules page.
- **O5. Browser.** The owner uses Chrome or Edge on Windows. Keep Alt+0–9. Do the Q8 browser check in Chrome or Edge on Windows. Firefox and macOS are not supported for the keys. The command line and clicks still work there.
