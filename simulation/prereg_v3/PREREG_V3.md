# Pre-registration v3: dependence with shared bias, dependence-aware alarm, credit with forgetting

Written before any run of the code described here. New seeds 2000–2029 (never used before).
All other parameters take the defaults of `aepso.py` unless stated.

## Motivation (from the exploratory analyses of v1/v2)
Lens divergence and Shapley credit were tested where theory predicts they should not help:
dependent observations carried no shared bias, claims had little independent evidence, and the lens never forgot.
These three tests examine the conditions in which the protocol says the mechanisms should work.

## World extension: laboratories with shared bias
Agents are grouped into 10 laboratories of 4. Exactly 3 laboratories (chosen at random per seed) are flawed:
all their members use the flawed method (artifact bias 0.9, as before). With probability `rho_lab = 0.3`
an agent replicates the highest-state claim already observed by a lab-mate and not yet by itself, instead of
moving (internal confirmation, the mechanism behind author overlap in the FReD replay). Community replication
(`rho = 0.2`) is unchanged and is drawn first.

Two lenses are computed on the same log:
- agent-level replication lens (dependence-blind): one vote per agent, as in v1;
- laboratory-level replication lens (dependence-aware): one vote per laboratory (all observations of the lab pooled).
In condition `LAB-A` the community accepts claims by the agent-level lens, in `LAB-L` by the laboratory-level lens.
Both conditions: KDP without absorption, admission m = 2 (agents or labs respectively), stationary field.

## Hypotheses and tests (Holm adjustment over H5–H7, alpha = 0.05, one-sided as stated)
- **H5 (dependence-aware aggregation).** Knowledge-state error at the final iteration (mean |S − T| over admitted
  claims) is lower under `LAB-L` than under `LAB-A`. Paired Wilcoxon signed-rank over seeds, one-sided.
  Secondary (reported, not tested for confirmation): false canonization count, final regret.
- **H6 (dependence-aware alarm).** In `LAB-A` runs, the divergence |S_agent − S_lab| between the dependence-blind
  and dependence-aware lenses detects overstated claims (label B: among claims with all-evidence estimate ≥ 0.4,
  true value < 0.3) with higher AUC than a count of independent supporting agents (score = −count).
  Paired Wilcoxon signed-rank on per-run AUC differences, one-sided. Runs without positives or negatives are excluded.
  Secondary: AUC of a count of independent laboratories (a simple baseline that already uses dependence information).
- **H7 (credit with forgetting).** In the paradigm-shift field, KDP without absorption (m = 2, no labs),
  Spearman correlation between Shapley credit and true contribution (definitions of v1) is higher with memory decay
  (`tau_mem = 25`) than without (`tau_mem = inf`). Paired Wilcoxon signed-rank, one-sided; 100 orderings.

## Reporting
All three results are reported whatever their outcome, with paired mean differences and bootstrap 95% intervals.
