# SANOS held-out fit: the mid weight `eps`

Synthetic data only. Black-Scholes and Heston option books; no market data of any kind.

The default mid weight is the paper's recommended value, `DEFAULT_EPS = PAPER_EPS = 1e-8` (Remark 4.1 item 3). `HELDOUT_EPS = 0.01` is an opt-in: pass `SanosFitter(eps=HELDOUT_EPS)` when you want the held-out behaviour measured below. Existing callers that omit `eps` keep the paper setting.

## What was measured

Each book has six expiries (0.05 to 2 years) with 31 out-of-the-money quotes per expiry. Mids carry relative noise of 0.2, 0.5, 1 or 2 percent, and the half-spread is 1, 2 or 5 percent of the price. In each expiry, 20 percent of the strikes (drawn without replacement) are left out, the surface is fitted to the other 80 percent, and the share of held-out quotes whose model call lies inside their bid and ask is recorded. There are 30 seeds, 12 noise-by-spread cells and two books: 720 fits per model and book pair. A static-arbitrage check (bounds, call spread, butterfly, calendar, tolerance 1e-9 on prices, 1e-6 on density) runs on a dense grid inside the quoted range and on a wider grid.

The results are the mean over seeds of each seed's average over the 12 cells, with the standard error over seeds. "vs SVI" is the paired per-seed difference in points.

| Model | Black-Scholes held-out % | vs SVI (pts) | Heston held-out % | vs SVI (pts) | Violations |
|---|---:|---:|---:|---:|---|
| SANOS η = 0.1, `eps` = 1e-8 (default) | 73.3 ± 0.8 | -13.7 ± 0.8 | 74.8 ± 0.8 | -7.3 ± 0.6 | 0 |
| SANOS η = 0.1, `eps` = 0.01 (opt-in) | 79.6 ± 0.6 | -7.4 ± 0.6 | 79.4 ± 0.7 | -2.7 ± 0.6 | 0 |
| SANOS η = 0.25, `eps` = 1e-8 (default) | 76.7 ± 0.8 | -10.3 ± 0.7 | 76.6 ± 0.7 | -5.5 ± 0.5 | 0 |
| SANOS η = 0.25, `eps` = 0.01 (opt-in) | 82.6 ± 0.6 | -4.4 ± 0.5 | 82.3 ± 0.6 | +0.2 ± 0.5 | 0 |
| Raw SVI | 86.9 ± 0.4 | n/a | 82.1 ± 0.6 | n/a | 0 in the quoted range; 5.4 percent of fits have some outside it |
| Ceiling: the noise-free price | 88.5 ± 0.3 | | 88.5 ± 0.3 | | |

The ceiling is the share of held-out quotes that contain the noise-free price. No fitter can reliably beat it, because the quotes themselves are noisy.

## How to read this

The table gives, for each fitter, the share of held-out quotes (20 percent of strikes per expiry, removed before the fit) whose fitted price falls inside the quote's bid and ask, as a mean with its standard error over 30 seeds, on synthetic Black-Scholes and Heston books. "vs SVI" is the paired difference per seed. The default mid weight is the paper's recommended 1e-8; with that setting SANOS trails raw SVI by 5 to 14 points. Passing `eps=HELDOUT_EPS` (0.01) gains 5 to 6 points, ties SVI on the Heston books at η = 0.25, and stays about 4 points behind on Black-Scholes. The mechanism: a tiny `eps` makes every in-spread fit equally good, so the solver parks the outermost quotes at the ask edge, and strikes beyond the last remaining quote are priced about 10 percent too high (the share of those that land inside their spread rises from about 5 to 16 percent to about 45 to 63 percent). Strikes between remaining quotes barely change, and the in-sample fit and the arbitrage count do not change. The table does not show how any of this behaves on real option chains. SVI is favoured on Black-Scholes books because a flat smile is inside its family. Noise caps every column at about 88 percent. The opt-in value was picked from a plateau between 0.001 and 1 on these same synthetic books, not on separate ones.

## The opt-in

`SanosFitter` takes `eps` (the weight of the distance from the mid in the objective). The default remains `PAPER_EPS`. `HELDOUT_EPS = 0.01` is the opt-in. A weight of 0.001 to 1 gave the same held-out share to within a point; 0.0001 recovered most of the gain and 1e-6 none. `eps = 1` costs half a point of in-sample share. The value 0.01 also kept a tight 1e-9 calendar check unchanged on a committed synthetic chain; at 0.1 and 0.0001 that check found calendar discrepancies of 1.2e-9 to 1.4e-9, which is interior-point solver noise rather than a real violation, and a separate fragility of the 1e-9 bar.

## What was ruled out

Each of these was switched on its own, on 20 seeds, with the paper's `eps`: the at-the-money variance taken from the bid, mid or ask (about 0.3 points); the strike fill `dx` from 0.01 to 0.25 (-2 to +1.7 points); tighter or wider wing nodes (-0.6 to +1.4 points); no clip-and-tilt projection (zero change: the projection moves the weights by about 1e-14); the PCHIP time blend (zero change, because held-out strikes sit at fitted expiries); simplex instead of interior point (13 points worse with the paper's `eps`, no change once `eps` is 0.1). With `eps` = 0.1 none of those mattered by more than 0.4 points, apart from wing nodes tightened to 5 percent beyond the quotes (-2.5 points).
