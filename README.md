# KBO Count Game Theory, Absorbing Markov Chain & 2D Optimal Pitch Surface (2023–2026)

**English** | [한국어](README.ko.md)

> **Throwing a Waste Pitch at 0-2 Quietly Bleeds Expected Runs** — Quantifying KBO ball-strike count dynamics across **882,837 3D tracked pitches** (`223,645` plate appearances; `55,832` `0-2` pitches) using a **12-state absorbing Markov chain `(I - Q)^(-1) R`**, **2D kernel-smoothed spatial expected-wOBA surfaces**, **Frisch-Waugh-Lovell within-pitcher fixed effects**, and symmetric **0-0 / 3-0 batter game theory**.

![Hero — Incheon Stadium Twilight Scoreboard](magazine/hero_대표사진_16x9.jpg)

---

## Key Empirical Findings

### 1. 12-State Absorbing Markov Count Matrix (`RE12 / wOBA12`)
- Fundamental matrix `N = (I - Q)^(-1)` matches empirical KBO terminal `wOBA` across all 12 ball-strike states to within **`.0021` max absolute error**.
- Expected remaining pitches: `0-0 = 3.92`, `0-2 = 2.51`, `3-2 = 1.40`.
- Single-pitch Ball-vs-Strike `wOBA` spread: `0-0 = 94p` (`.280 vs .374`), `0-2 = 240p`, `2-2 = 391p`, `3-2 = 690p`.

![FIG 01 — 12-State Markov Count Matrix](magazine/charts/fig1_markov_count_value_matrix.png)

### 2. The 0-2 Waste-Pitch Paradox & U-Shaped Optimization Curve (`N = 55,832`)
- **54.4%** of KBO `0-2` pitches land `>10 cm` outside the strike zone — and **`23.4%` (`13,051` pitches) miss by `>30 cm`**, where batters swing just **`9.1%`** of the time (`wOBA = .2244`, `BB% = 4.32%`).
- **Global Optimum**: **`0–5 cm` Tight Shadow (`9.2%` of pitches)** generates `71.0%` swing rate and **`.1858 wOBA`** (`-38.6p` better than `>30 cm` extreme waste).
- **Confounder Control (Within-Pitcher + Pitch-Type + Year Fixed Effects)**:
  - `0–5 cm Tight Shadow` vs. `>30 cm Extreme Waste`: **`-0.0356 wOBA` (`t = -5.00, p = 0.000001`)**.
  - `In-Zone Edge` vs. `>30 cm Extreme Waste`: **`-0.0219 wOBA` (`t = -3.75, p = 0.00018`)**.
  - `0–10 cm Shadow` vs. `>10 cm Waste`: **`-0.0151 wOBA` (`t = -3.03, p = 0.0024`)**.
- **ABS Era Amplification**: Shadow vs. Waste gap widened from **`-8p` (2023 Human: `.211 vs .219`)** to **`-21p` (2024–2026 ABS: `.190 vs .211`)**.

![FIG 02 — 0-2 2D Optimal Pitch Surface & Radial Optimization](magazine/charts/fig2_02_count_2d_optimal_surface.png)

### 3. Pitch-Type Stratification & Symmetric Batter Game Theory (`0-0` & `3-0`)
- **Crucial Pitch-Type Nuance**: The `0-2` waste penalty concentrates heavily in **Fastballs (`Shadow .194 vs Waste .225, +31p, p = 0.00001`)**, while **Breaking Balls (`SL/CU`) show virtually zero penalty (`.199 vs .202, p = 0.68`)** because high-drop sweepers/curves still induce swings below the zone.
- **`0-0` First Pitch (`223,645` pitches)**: Batters take **`53.8%`** of Heart first pitches even though swinging yields **`+69.4p wOBA` (`.347 vs .277`)** (`2-0` Heart is identically **`+69.4p`**).
- **`3-0` Green Light Asymmetry (`10,592` pitches, `4.2%` swing)**: Heart ambush earns **`+81p` (`.567 vs .486`)**, but Edge swings lose `-36p` and Ball swings collapse by **`-305p` (`.355 vs .659`)** — mathematically explaining why automatic take is a rational Nash equilibrium for average hitters.

![FIG 03 — Pitch-Type Stratification & Batter Game Theory](magazine/charts/fig3_pitch_type_fe_and_batter_gametheory.png)

### 4. Repeatable Habit vs. Outcome Noise & Free-Win Counterfactual
- Pitcher `0-2` Waste% repeats strongly (**`YoY r = 0.480, p < 0.0001, N = 192`**), whereas single-season `0-2 wOBA` is pure sample noise (**`YoY r = 0.003`**) — explaining why inefficient pitching habits persist.
- **2024–2026 ABS Team Execution**: Most aggressive attackers **KT (`50.8%` waste, `2.10%` BB)**, **Kiwoom (`51.5%`)**, **Hanwha (`52.7%`, league-best `.201 wOBA`)** vs. highest waste **Samsung (`58.5%`, league-worst `.218 wOBA`)**.
- **Counterfactual Impact**: Converting a team's **`326`** annual `>30 cm` `0-2` waste pitches into `0–5 cm` tight shadow saves **`9.8 runs (~1.0 win/team-season)`** at zero payroll cost (theoretical execution ceiling).

![FIG 04 — 10-Team & 123-Pitcher 0-2 Execution Efficiency](magazine/charts/fig4_kbo_teams_and_pitchers_02_efficiency.png)

---

## Quick Verification

```bash
python3 scripts/portfolio_demo.py
```

## Repository Layout

```text
├── magazine/
│   ├── KU_SDA_매거진_원고_KBO카운트게임이론.md   # Full Korean KU-SDA magazine feature
│   ├── KU_SDA_매거진_웹프리뷰.html               # Standalone responsive HTML preview
│   ├── hero_대표사진_16x9.jpg                    # Incheon Stadium twilight scoreboard (CC BY-SA 4.0)
│   └── charts/                                  # 4 Matplotlib R&D figures (240-DPI PNG + SVG)
├── reports/
│   └── KU_SDA_KBO카운트게임이론_리포트.pdf        # Clean 4-page print-ready report
├── outputs/data/
│   ├── kbo_count_gametheory_verified.json       # Verified Markov, 2D surface, FE & team JSON
│   ├── 01_kbo_12count_markov_matrix.csv         # 12-state Markov value & leverage table
│   ├── 02_02_count_radial_and_pitchtype.csv     # 0-2 radial optimization profile
│   ├── 03_batter_count_swing_vs_take.csv        # 0-0 / 2-0 / 3-1 / 3-0 batter Swing vs Take
│   └── 04_kbo_teams_02_efficiency_abs.csv       # 10-team 2024–2026 ABS 0-2 execution table
└── scripts/
    ├── portfolio_demo.py                        # Instant zero-dependency verifier
    ├── compute_kbo_count_gametheory.py          # Full 882K-pitch Markov & FE pipeline (CLI)
    └── make_kbo_count_gametheory_charts.py      # Portable Matplotlib figure generator
```

- License: [MIT](LICENSE) · Hero Photo: Wikimedia Commons (Kp_d, CC BY-SA 4.0)
