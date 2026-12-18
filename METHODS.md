# Model and experimental design

## Problem definition

A provider chooses which candidate edge servers to activate before observing uncertain workload. After workload is realized, admissible demand is routed to active servers subject to capacity and modeled latency eligibility. Unserved edge workload is assigned to a penalized fallback channel rather than being treated as latency compliant.

Sets: demand zones i, candidate edge sites j, equally likely scenarios s. Let A be the set of links whose modeled latency L_ij is at most 18 ms. Let x_j be a binary activation variable, y_ijs nonnegative routed workload and u_is nonnegative fallback workload. Let f_j be activation cost, C_j capacity, d_is demand, c_ij assignment cost and p fallback penalty.

```text
minimize    sum_j f_j x_j + (1/S) sum_s [sum_(i,j in A) c_ij y_ijs + p sum_i u_is]
subject to  sum_(j: (i,j) in A) y_ijs + u_is = d_is,  for each i,s
            sum_(i: (i,j) in A) y_ijs <= C_j x_j,   for each j,s
            x_j in {0,1}, y_ijs >= 0, u_is >= 0.
```

Costs are synthetic, normalized units (not dollars). Workload is normalized, not measured headset requests or bit rates. The fallback channel ensures complete recourse but is not evidence of delivering a deadline-compliant XR experience.

For a first-stage x, each scenario LP yields demand equality dual multipliers alpha_is and capacity inequality dual multipliers beta_js <= 0. The valid multi-cut is

```text
theta_s >= sum_i d_is * alpha_is + sum_j C_j * beta_js * x_j.
```

The master minimizes activation cost plus average theta. Nonnegative theta variables and dual-valid cuts define a lower bound. Evaluating any binary x in every scenario defines a feasible upper bound. Learned seeds add valid cuts at the predicted design. All binary decisions remain free in the master problem. The solver uses the master dual bound as the lower bound.

### Learning workflow

- Train on 60 seeds (100-159), with 7-11 sites, 14-20 zones, and 4-7 scenarios per instance.
- Produce labels from the exact extensive-form MILP. Each row is one site's feature vector and its optimal binary activation label.
- 14 features: capacity, fixed cost, relative cost, site coordinates, reachable-zone count, eligible demand, peak reachable demand, weighted link cost, nearest competitor distance, exclusive demand, demand/capacity ratio, nearby capacity and potential fallback-cost savings.
- Train one random forest (180 trees, minimum leaf size 3, class balancing, random seed 19), no hyperparameter search on the test set.
- Hold out 18 entire instances (seeds 1000-1017) with 9/11/13 candidates, 17/20/24 demand zones and 5/6/7 scenarios. The 13-site tier is outside the training site-count range.
- Use probability >= 0.5 for the ML seed. Greedy and random each use one starting design too. Cold uses no seed. Seed LP evaluations are included in reported solver time and recourse solves. Online seed generation is included in full runtime. Offline training is reported separately.
- Additional pilot uses three larger seeds (2000-2002), with 16/20/24 sites and 8/10/12 scenarios, nominal 12-second solver time limits. It is descriptive, not a robust scalability claim.


## Evaluation data

- `benchmark.csv`: one method/instance row, objective, master bounds, exactness, runtime, fallback and size.
- `seed_quality.csv`: initial objective gap versus exact oracle.
- `test_predictions.csv`: site-level labels and predictions, not used for training.
- `training_features.csv`: training data and exact labels.
- `convergence.csv`: every Benders master iteration.
- `stress.csv`: separate three-instance scaling pilot.
- `metadata.json`: versions, time budgets, seeds, metrics and caveats.
- `agent_offline_demo.json`: deterministic tool execution trace, not an LLM output.
