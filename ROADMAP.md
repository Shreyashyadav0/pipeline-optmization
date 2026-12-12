# Roadmap

Twelve weeks of real work. One item is roughly one sitting; tick them off in
order. Nothing here is padding — each item either fixes a weakness the
benchmark already exposes or adds a piece the dissertation will need.

## Weeks 1-3: make the simulator worth beating

- [x] 1. Add a transient (line-pack) mode so one simulation takes ~0.5 s instead of microseconds. This is the experiment the current README admits is missing.
- [ ] 2. Re-run the benchmark in slow mode. Report whether the adaptive surrogate now wins on total wall-clock time, not just call count.
- [ ] 3. Add a third objective — total fuel gas consumed — and report the power/fuel trade-off curve.

## Weeks 4-6: stronger surrogates

- [ ] 4. Replace the MLP with a Gaussian process and report predictive intervals on delivery pressure. The peak-pressure R² of 0.69 says the current model is weakest exactly where feasibility is decided.
- [ ] 5. Add a second surrogate — gradient-boosted trees — and compare on held-out error.
- [ ] 6. Sweep the training budget (50, 100, 200, 400 samples) and plot power error against cost.

## Weeks 7-9: harder network

- [ ] 7. Add a branched network with a flow split, so the decision vector includes how much gas goes each way.
- [ ] 8. Add a compressor map with a surge margin constraint.
- [ ] 9. Add a scenario sweep over demand (3, 5, 7 MMSCMD) and report how the optimal ratios move.

## Weeks 10-12: write it up

- [ ] 10. Turn the results into a short technical report (4-6 pages) with the figures from items 3, 6 and 9.
- [ ] 11. Add unit tests for `network.py` — mass balance, pressure monotonicity, and the ratio bounds.
- [ ] 12. Tag `v0.1.0` and write the release note.
- [ ] 13. Send the report to Prof. Arya with the one-page proposal.
- [ ] 14. Submit the report to a workshop or as an arXiv preprint.

## Standing habits

- [ ] Commit real work most days. A commit that changes a number, a test or a paragraph counts. An empty commit does not.
- [ ] Every Friday: update the results table in the README if anything moved.
