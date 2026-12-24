# Beat the slime mould — entry

Practice score: **67.7** (Berlin 42.3, Madrid 61.5, Seoul 64.3, Vienna 67.0,
Warsaw 103.3; real railway beaten in 5 of 5 cities). See `score.json` and
`preview.png`, both produced by the kit's `score.py` running this `entry.py`.

## Submission text

1. Practice score 67.7, beating the real railway in all five practice cities (42.3 / 61.5 / 64.3 / 67.0 / 103.3).
2. The recipe grows a network on a hex lattice plus the peaks, greedily adding the track kilometre with the best combined payoff in newly covered people, detour removed, and bridge risk closed, against coverage/detour/cut-off targets that adapt to the city's population and density. It then prunes redundant track, runs large-neighbourhood search (destroy and regrow districts), and finishes with simulated annealing that also slides junction nodes toward their neighbours and nearby population.
3. The biggest track saving came from pricing each candidate kilometre by its marginal benefit instead of growing a uniform grid, and from annealing node positions so junctions sit where the people are rather than on a fixed lattice.
4. Most likely failure point: a final city whose real railway is far denser than any practice city (people_near well above ~0.79), where the adaptive coverage target could undershoot and score 150.

## Method

- Candidate graph: the 50 peaks plus a 1.1 km hex lattice kept where local
  population, a nearby peak, or the peak-MST corridor justifies it; edges from
  Delaunay triangulation, k-nearest neighbours, peak chords, and the peak MST.
- Targets adapt to the input only: coverage target rises with total population
  and population-weighted cell density (tanh-capped), detour target falls
  slightly with both, cut-off target is fixed at 0.016. No city is recognised;
  one recipe runs everywhere.
- Greedy marginal-benefit growth from the peak MST, then reverse-delete
  pruning, large-neighbourhood search with seeded jitter, and simulated
  annealing (move node / add / remove / shortcut / split edge) under a
  penalty objective for the three tests. The shortest feasible result wins.
- Deterministic: fixed seeds and fixed step counts (scaled only by input
  size), no wall-clock decisions, no internet, no stored networks or place
  lists. Runtime on the practice cities: 153–289 s each.
- Dependencies: numpy and scipy only.

Run it the kit's way: `python score.py --run entry.py --out out`
