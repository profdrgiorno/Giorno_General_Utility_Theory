# A General Utility Theory: The Superstatistics of Physics and Economics

**J. Giorno, PhD** — Graduate Program in Economics, Maringá State University (UEM), Brazil; PhDRisk Ltda, Maringá.
Paper VIII of the research programme *A New Dynamic Economic and Democratic Theory*, which began in 1993 with *The Quantum of Knowledge Theory*. All of the programme's work: [github.com/profdrgiorno](https://github.com/profdrgiorno).

## The idea in one paragraph

A leaf falls on a river. When the river is deep the leaf floats calmly; when it runs low the leaf is thrown from stone to stone. The image comes from fishing trips to the rivers of the Pantanal, where a flood pulse fills the plains every rainy season and leaves them dry every dry season. In markets, the leaf is the price, the river is liquidity, and the streams are the traders who supply it. There is a second river inside people: the fear with which investors face a crash. The paper shows that one mathematical structure, a superstatistics (a simple law averaged over a slowly fluctuating parameter), describes all of these. Put on the Gaussian law of returns it gives fat tails; put on the exponential law of marginal utility it gives the **General Giorno Utility**, whose χ² class is the **Giorno–Tsallis utility**, with CRRA and CARA as special cases.

## What is in the paper

- A history of the river in physics (Brown 1827, Einstein, Markov, Itô, Feller, Beck–Cohen superstatistics, Brownian yet non-Gaussian diffusion) and in economics (Bachelier, Mandelbrot, Clark, Hamilton, Arrow–Pratt, Kimball, HARA, mixed risk aversion), with a clear list of what is known and what is new.
- **The General Giorno Utility**: marginal utility as an average of CARA over any law of fear, sorted into the three universality classes of superstatistics (χ², inverse χ², lognormal). Prudence and temperance are moments of fear, and each class ties temperance to prudence by its own law, so the class can be tested.
- **The risk side**: when liquidity follows Feller's process, returns are q-Gaussian, and the Feller no-drought condition holds exactly when return variance is finite, q_r < 5/3. The same three classes on returns are the Student-t, variance-gamma and lognormal-clock models.
- **Evidence**: on daily S&P 500 returns from 1928 to 2026, a single river is rejected in favour of two regimes, and a real-time stress index dates 28 stress episodes. 14 of the 15 worst days of the century came when the market was already in stress the day before.
- **What is still open**: the order of fear, η (or q_u), has a clear meaning and a sharp test but no estimate yet. Published measurements of prudence do not pin it down, and in part of the evidence prudence falls below risk aversion, which no General Giorno utility allows. The paper says so, and invites others to test the theory, extend it where the data agree, and reject it where they do not.

> "I will not change the evidence to fit the theory. I will improve the theory to explain the evidence."

## Repository

| Folder | Contents |
|---|---|
| `paper/` | The paper: LaTeX source (one self-contained `.tex`), PDF, and the stress-index figure. |
| `code/verify_theory.py` | Numerical checks of the propositions: the Giorno–Tsallis tilt and its special cases, the superstatistics of fear, the three classes of the General Giorno Utility, the Gamma-jump closure and identification, and the order of fear implied by published estimates. Runs in seconds. |
| `code/simulate_feller_river.py` | The leaf on the river simulated: Feller depth gives Student-t returns with ν = 2a, and the result fades toward the Gaussian when depth moves fast relative to the return interval. About half a minute. |
| `code/giorno_qr_estimates.py` | Two-state Student-t hidden Markov model of daily returns, with and without Bernoulli–Gamma jumps (exact forward filter, Gauss–Laguerre quadrature): tail index q_r by regime and the daily stress index. Works on any index. |
| `code/plot_stress_index.py` | Draws the stress-index figure. |
| `results/` | The paper's estimates (`hmm14_sp500_estimates.json`), the daily stress index 1928–2026, the 28 stress episodes, and the published-estimate conversions (`eta_from_literature.csv`). |
| `data/README.md` | How to download the S&P 500 data. |

## Reproduce

```bash
pip install -r requirements.txt
cd code
python verify_theory.py
python simulate_feller_river.py
python giorno_qr_estimates.py ../data/GSPC_daily_1928.csv            # full model with jumps: several minutes per start
python giorno_qr_estimates.py ../data/GSPC_daily_1928.csv --no-jumps # two-regime model only, seconds
python plot_stress_index.py --prices ../data/GSPC_daily_1928.csv --index ../results/sp500_stress_index_1928_2026.csv
```

The likelihood with jumps has several local optima, so `giorno_qr_estimates.py` fits it from several starting points and keeps the best.

## On the use of artificial intelligence

The ideas, the questions and the direction of this work are the author's: abstraction, imagination, real ideas and the proposition of problems, together with supervising and questioning the AI. An AI assistant (Claude, by Anthropic) helped with the literature search, with connecting ideas across fields, with drafting and checking the propositions, and with the code in this repository.

## How to cite

Giorno, J. (2026). *A General Utility Theory: The Superstatistics of Physics and Economics*. Working paper, Graduate Program in Economics, Maringá State University. https://github.com/profdrgiorno
