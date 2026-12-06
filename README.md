<div align="center">

# Repair the Amplifier, Not the Symptom

<h3 align="center">Stable World-Model Correction for Agent Rollouts</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2607.01767"><img src="https://img.shields.io/badge/arXiv-2607.01767-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.13%2B-3776AB.svg" alt="Python 3.13+"></a>
</p>

<p align="center">
  <strong>Anonymous Authors</strong>
</p>

<p align="center">
  <a href="#-paper"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="#-pipeline"><b>Pipeline</b></a> &nbsp;·&nbsp;
  <a href="#-motivation"><b>Motivation</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-results"><b>Reproducing Results</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

Official implementation of <strong>WM-SAR</strong> (World-Model Subgraph Amplification Repair), a world-model corrector that repairs failed agent rollouts by targeting the causal subgraph that repeatedly amplifies error, rather than patching the most visible local symptom.

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | Can agent rollout failures be repaired by correcting the causal amplifier rather than the final symptom? |
| **Core method** | WM-SAR identifies stable repair regions in failure graphs and compares subgraph repair against pointwise correction. |
| **Included artifacts** | Synthetic and LLM experiments, budget studies, benchmark topology tests, and API references. |
| **Fast validation** | `python experiments/run_all.py` |
| **Paper-scale reproduction** | Synthetic, parametric, subgraph-vs-pointwise, spectral, context-limited, and optional LLM repair experiments. |

## 📄 Paper

**Repair the Amplifier, Not the Symptom: Stable World-Model Correction for Agent Rollouts**  
Anonymous Authors. arXiv:2607.01767, 2026.

Paper: [arXiv abstract](https://arxiv.org/abs/2607.01767) · [PDF](https://arxiv.org/pdf/2607.01767)

## 🧩 Pipeline

<p align="center">
  <a href="figures/pipeline.pdf"><img src="figures/pipeline.png" width="640" alt="Three repair strategies for failed agent rollouts"></a>
</p>

<div align="center">

<sub>Selectable-text figure: [PDF](figures/pipeline.pdf) · [SVG](figures/pipeline.svg).</sub>

</div>

Greedy point repair sends only the most visible failed node to the LLM, and local repair expands to a fixed neighborhood. WM-SAR instead scores the failure graph with GEAF, grows a compact relief region, and gives the LLM the connected subgraph that is most responsible for error amplification.

## 💡 Motivation

<p align="center">
  <a href="figures/intuition.pdf"><img src="figures/intuition.png" width="640" alt="Why pointwise repair fails to suppress error re-amplification"></a>
</p>

<div align="center">

<sub>Selectable-text figure: [PDF](figures/intuition.pdf) · [SVG](figures/intuition.svg).</sub>

</div>

Pointwise and shallow local repairs can make individual nodes look correct while leaving the amplification chain intact. WM-SAR severs the high-coupling repair region so downstream error growth is suppressed rather than merely delayed.

## 📖 Overview

Persistent agents fail inside large planning graphs, not only at isolated prediction nodes. WM-SAR is a graph-based framework for repairing those failed rollouts in place. It converts a failed rollout into a *failure graph*, computes a Graph Error Amplification Factor (GEAF) to identify where errors are repeatedly amplified, and extracts a compact connected repair region with a seed-grow-prune algorithm. The resulting context is small enough for realistic LLM repair calls while still covering the causal subgraph that drives the failure.

## ✨ Key Contributions

- Converts failed agent and world-model rollouts into directed failure graphs.
- Identifies error-amplifying regions with GEAF spectral/random-walk scores.
- Extracts compact connected repair subgraphs with seed-grow-prune search.
- Compares WM-SAR with greedy point repair, local k-hop repair, window repair, engineering correctors, and LLM baselines.
- Runs core graph-simulation experiments without API keys; model API credentials are needed only for optional LLM repair experiments.

## 💻 Requirements

```bash
pip install -r requirements.txt
```

Dependencies:
- `numpy>=1.24`
- `scipy>=1.10`
- `networkx>=3.0`
- Optional model-client libraries for LLM experiments only

Tested with Python 3.13.7.

## 🚀 Quick Start

```python
from wm_sar import data_generator as dg, failure_graph as fg, baselines as bl, repair_executor as re_

rollout = dg.generate_agent_wm_rollouts(n=1, seed=42)[0]

G = fg.agent_rollout_to_graph(rollout)
print(f"Failure graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

plan = bl.wm_sar(G)
print(f"Region: {len(plan.nodes)} nodes, token cost: {plan.token_cost}")

rec = re_.measure_recovery(G, plan.nodes)
print(f"Recovered: {rec['recovered']}, IoU: {rec['region_iou']:.3f}")

all_plans = bl.all_baselines(G, budget=6)
all_plans["WM-SAR"] = bl.wm_sar(G, budget=6)
for name, p in sorted(all_plans.items()):
    r = re_.measure_recovery(G, p.nodes)
    print(f"{name:<30} rec={r['recovered']}  cost={p.token_cost}")
```

## 🧪 Reproducing Results

### Non-LLM experiments (no API key needed)

```bash
python experiments/exp_agent.py
python experiments/exp_benchmarks.py
python experiments/exp_budget.py
python experiments/exp_cascade_gain.py
python experiments/run_all.py
```

Legacy spec-aligned experiments (n=200):
```bash
python experiments/exp1_agent_wm_repair.py
python experiments/exp2_parametric_gwm_repair.py
python experiments/exp3_subgraph_vs_pointwise.py
python experiments/exp4_spectral_reduction.py
python experiments/exp5_context_limited.py
python experiments/exp6_ablation.py
```

### LLM experiments (requires model API credentials)

```bash
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://your-compatible-endpoint/v1"
export LLM_MODEL="your-model-name"

python experiments/exp_agent_llm.py
python experiments/exp_multiapi.py
```

All results are saved as JSON to `experiments/results/`.

## 📁 Repository Structure

```text
.
|-- figures/
|   |-- pipeline.png
|   `-- intuition.png
|-- experiments/
|-- wm_sar/
|   |-- __init__.py
|   |-- amplification.py
|   |-- baselines.py
|   |-- benchmark_graphs.py
|   |-- data_generator.py
|   |-- failure_graph.py
|   |-- llm_baselines.py
|   |-- llm_client.py
|   |-- metrics.py
|   |-- region_extractor.py
|   |-- repair_executor.py
|   |-- act_text.py
|   `-- text_scenarios.py
|-- requirements.txt
`-- README.md
```

## 🧰 API Reference

### `WMSARConfig`

```python
from wm_sar.region_extractor import WMSARConfig

cfg = WMSARConfig(
    H=4,
    weight_norm=1.0,
    max_region_size=20,
    n_seeds=6,
    lambda1=1.2,
    lambda2=1.5,
    lambda3=0.1,
    merge_tau=0.5,
    gamma=0.95,
    use_geaf=True,
    use_coupling=True,
    use_growing=True,
    use_pruning=True,
    use_rho_relief=True,
)
```

### `WMSAR.repair_region(G)`

```python
from wm_sar.region_extractor import WMSAR, WMSARConfig
import networkx as nx

extractor = WMSAR(WMSARConfig())
region: set[str] = extractor.repair_region(G, budget=14)
```

The returned set is one connected region and never exceeds the supplied
node-cost budget. If no complete candidate fits, the extractor returns the
best affordable singleton (or an empty set when nothing is affordable).

Input graph `G` is an `nx.DiGraph` where each node has attributes:
- `err` (float): observable error signal at this node
- `state` (np.ndarray, optional): 8-dim state vector
- `uncertainty` (float, optional): prediction uncertainty

### `run_all_baselines(G, budget=6)`

```python
from wm_sar.baselines import all_baselines

plans = all_baselines(G, budget=6)
```

### Building a failure graph from your own rollout

```python
from wm_sar.failure_graph import agent_rollout_to_graph
G = agent_rollout_to_graph(rollout)
```

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{song2026repair,
  title         = {Repair the Amplifier, Not the Symptom: Stable World-Model Correction for Agent Rollouts},
  author        = {Xinyuan Song},
  year          = {2026},
  eprint        = {2607.01767},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.01767}
}
```

## 📜 License

MIT
