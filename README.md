# EdgeOpt Lab

**Can better predictions speed up exact optimization?** This experiment uses a random forest to propose which edge servers to activate before demand is known. A two-stage stochastic model routes simulated XR workloads once demand is observed. Multi-cut Benders decomposition evaluates the proposed design and can change any activation decision.

[Research brief (PDF)](EdgeOpt_Research_Brief.pdf) · [Model and experiment design](METHODS.md) · [Measured results](results/benchmark.csv) · [Tests](tests/test_edgeopt.py)

## Main finding

On 18 held-out synthetic instances, the learned model predicted server activations more accurately than a greedy heuristic. Greedy initialization gave lower-cost starting designs and shorter median solve times. All four Benders variants certified the same optimal objective as a separately implemented extensive-form mixed-integer program on every main test instance.

| Method | Site F1 ↑ | Median initial cost above optimum ↓ | Median solve time ↓ | Median master iterations |
|---|---:|---:|---:|---:|
| Direct MILP | — | — | 0.241 s | — |
| Cold Benders | — | — | 0.534 s | 14 |
| Random initialization | 0.651 | 9.79% | 0.532 s | 12.5 |
| Greedy initialization | 0.765 | 2.21% | 0.452 s | 12 |
| Learned initialization | **0.861** | 4.80% | 0.559 s | 14 |

The direct MILP was fastest at these sizes. The learned initialization improved on cold Benders in 8 of 18 paired runs. Timing includes the online cost of producing a starting design and evaluating the scenario subproblems. Offline labeling and training took 8.48 s in the recorded run. Runtime depends on the machine and each method ran once per instance.

[Site predictions](results/test_predictions.csv) · [Initial design quality](results/seed_quality.csv) · [Bound convergence](results/convergence.csv) · [Run metadata](results/metadata.json)

## How the method works

1. **Choose servers.** A provider pays to activate servers before observing demand. The generator creates location-dependent latency, site capacity, scenario demand and local hotspots.
2. **Route workloads.** Each scenario has a linear program that routes work to active servers over eligible links. An 18 ms modeled cutoff excludes slow links. A fallback option incurs a penalty and does not count as deadline-compliant service.
3. **Learn an initial design.** A random forest uses 14 site features and optimal activation labels from 60 independent training instances. Training and test splits separate entire networks.
4. **Compute bounds.** Evaluating a candidate design gives an upper bound. Scenario duals yield valid cuts for the master problem. Predictions never fix variables, so even a poor prediction leaves the optimal solution accessible.

In a separate [scaling pilot](results/stress.csv), all methods found the reference objective for 16, 20 and 24 sites. At 24 sites, greedy and learned initialization reached the nominal 12 s limit with gaps of 0.054% and 0.126%. The direct MILP certified the optimum independently.

## Run locally

Use Python 3.10 or newer. The open-source HiGHS solver runs through SciPy. No API key or commercial solver license is needed for the benchmark.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --quick --out results_quick
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

### Reproduce the benchmark

These commands keep the recorded results intact. The full experiment uses 60 training instances, 18 held-out instances, and 3 additional larger instances.

```bash
python benchmark.py --out runs/full
python stress.py --out runs/full --limit 12
```

For timing comparisons, run on an idle machine with one thread per numerical library. Use [metadata.json](results/metadata.json) to check the original versions and seeds. The source files cover the [generator](edgeopt/instance.py), [exact solvers](edgeopt/solver.py), [learning and baselines](edgeopt/learning.py), and [stress test](stress.py). To regenerate the research brief from the bundled results, run `python make_report.py --out runs/brief.pdf` after creating the `runs` directory.

### Optional research assistant

```bash
python -m edgeopt.agent --demo
```

The offline demo calls three restricted tools to summarize results, inspect an instance, and run a solver. It outputs a [JSON trace](results/agent_offline_demo.json). The tool-calling protocol was tested with a mock model. No live LLM evaluation was performed.

For live mode, set `OPENAI_API_KEY` and `OPENAI_MODEL` in your local environment. An optional `OPENAI_BASE_URL` selects a compatible endpoint. The question and tool results go to that provider and its usage fees may apply. Keep credentials out of Git.

```bash
python -m edgeopt.agent --question "How often did learned initialization beat cold Benders? Check the benchmark."
```

## Scope

This AI-assisted research prototype uses synthetic workloads, normalized costs, and modeled latency. It has no headset measurements or user-perception data. Site-level F1 compares against one optimal design, and multiple designs can share the best objective. Future work could train directly on cost regret or the improvement in the master lower bound and evaluate repeated timings on measured workloads.
