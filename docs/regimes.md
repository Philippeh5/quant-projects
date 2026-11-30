# Market regimes and Value at Risk

**How it works**
- A hidden Markov model with two states (calm, turbulent) is fitted by expectation-maximisation (Baum-Welch), written by hand.
- Out of sample, only **filtered** probabilities are used: today's estimate relies on returns up to today.
- The average length of a regime is 1 / (1 - probability of staying).
- Value at Risk is forecast one day ahead in three ways, then breaches are counted and tested (Kupiec).

**How it is checked**: the model recovers known parameters on simulated data; the mean stay matches a simulation; no forecast moves
when future data changes.

**Limits**: Gaussian returns within a regime, parameters never re-estimated, Kupiec ignores whether breaches come in clusters.
