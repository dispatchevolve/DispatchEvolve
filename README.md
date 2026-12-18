<div align="center">

# DispatchEvolve

**Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints**

Zirui Yuan<sup>1,*</sup> · Tengfei Lyu<sup>1,*</sup> · Kai Wan<sup>2</sup> · Xu Liu<sup>2</sup> · Zhui Sun<sup>2</sup> · Zihao Lu<sup>2</sup> · Li Ma<sup>2</sup> · Hao Liu<sup>1,†</sup>

<sup>1</sup> HKUST(GZ) &nbsp; <sup>2</sup> Didichuxing Co., Ltd.

<em>Accepted at KDD 2027 · Applied Data Science Track</em>

<sup>*</sup> Equal contribution. Work done during internship at Didichuxing Co., Ltd. &nbsp; <sup>†</sup> Corresponding author

[**Project page**](https://dispatchevolve.github.io/) · [**Offline results**](https://dispatchevolve.github.io/#results) · [**Production A/B tests**](https://dispatchevolve.github.io/#production) · [**BibTeX**](#citation)

</div>

[**Run the synthetic demo**](code/README.md#quick-start) · [**Experiment settings**](code/README.md#paper-experiment-settings) · [**Critic training**](code/docs/critic-training.md)

## Overview

Industrial ride-hailing dispatch must balance completion, driver response, revenue, pickup time, and cancellations. Improving one metric in isolation can harm another; independently useful policy edits can also conflict when combined.

**DispatchEvolve connects scenario-specific policy search with whole-engine validation.** It discovers opportunities from decision traces, evolves the relevant policies under local guardrails, and integrates compatible edits using a cross-round Pareto archive. A model trained on historical A/B tests compares feasible engines in pairs. Pairwise wins determine the ranking for the next search round or online test, with hypervolume contribution and engine ID breaking ties.

![DispatchEvolve framework: trace-grounded local policy evolution and Pareto-guided global engine integration](assets/method-overview.png)

### Stage I · Trace-Grounded Local Policy Evolution

1. Use decision traces and replay outcomes to discover scenario-specific opportunities, each identifying a scenario, target objective, and relevant policies.
2. Filter opportunities with a preference-tuned Opportunity Critic.
3. Evolve only the relevant policies and validate edits on scenario replay under local guardrails.

### Stage II · Pareto-Guided Global Engine Integration

1. Model hard conflicts and soft interactions among successful local candidates.
2. Propose combinations using candidate relations and references from the Pareto archive.
3. Evaluate complete engines, retain globally feasible non-dominated improvements, and rank archived engines for the next round or online test.

## Key results

All changes below are relative to each city's incumbent production engine. Offline replay and online A/B tests are separate evaluations.

| Evaluation | Finding |
| --- | --- |
| Held-out replay · Cities A–D | All six objectives improve in **4/4 cities**, the only evaluated method to do so |
| Four-city mean feasible average improvement (FAI) | **0.350%**, versus **0.088%** for OpenEvolve, the strongest baseline by macro FAI |
| Evaluation efficiency | Across four cities, the average number of improved objectives reaches **6 of 6 after 15 equivalent engine evaluations**. The strongest baseline reaches 5 after 30. |
| Online completion rate | Up to **+1.07%** (City E, nominally significant) |
| Online GMV | Up to **+1.32%** (City A, nominally significant) |
| Online driver cancellations after acceptance | Up to **−3.09%** (City A, nominally significant) |
| Online limitation | City A has a nominally significant **+0.82% ETA regression** |

**Coverage:** 7 findings above; 4 offline cities, 6 objectives, and 6 comparison baselines; 4 online tests in Cities A, B, E, and F. Estimated CR and GMV changes are positive in all 4 online tests, but not all are statistically significant. Offline feasibility does not guarantee online non-regression.

[Evaluation efficiency](https://dispatchevolve.github.io/#efficiency) is measured during search. For each city, we track the largest number of objectives improved so far by a single engine that meets the broadcast-rate constraint, then average across cities. Replaying the full evolution set counts as one evaluation. A local replay counts in proportion to the fraction of the set it covers.

### Held-out offline performance

Two consecutive weeks of dispatch logs are split into an evolution week and a held-out test week. Positive, direction-aligned values indicate improvement: increases in CR, AR, and GMV; reductions in ETA, PCAA, and DCAA.

| City | FAI (%) | CR (%) | AR (%) | GMV (%) | ETA (%) | PCAA (%) | DCAA (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | **0.616** | +1.193 | +1.475 | +0.290 | +0.011 | +0.149 | +0.578 |
| B | **0.300** | +0.717 | +0.459 | +0.032 | +0.125 | +0.084 | +0.384 |
| C | **0.195** | +0.204 | +0.209 | +0.018 | +0.367 | +0.085 | +0.285 |
| D | **0.290** | +0.124 | +0.706 | +0.395 | +0.022 | +0.196 | +0.299 |

**Coverage:** 4 city rows × 6 objectives = **24/24 positive objective changes**, with no missing entries. FAI is the arithmetic mean of the six changes only when all six strictly improve and the BR change is greater than −0.5%; otherwise it is zero. BR is a separate feasibility constraint, not a seventh averaged objective.

CR: completion rate · AR: answer ratio · GMV: gross merchandise value · ETA: estimated time of arrival · PCAA/DCAA: passenger/driver cancellation after acceptance · BR: broadcast rate.

See the [full offline comparison](https://dispatchevolve.github.io/#results) and [online estimates with p-values](https://dispatchevolve.github.io/#production).

## Guide to the accepted paper

- **Algorithm and notation.** Section 3 describes both stages. Appendix A gives the notation and pseudocode.
- **Search under a fixed budget.** Section 3.3 gives a lower bound on success probability under two conditional probability assumptions. Section 4.2 and Figure 3 report replay efficiency.
- **Preference learning.** Section 3.4 explains the opportunity critic and pairwise engine ranking. Appendix B.3 gives the training objective.
- **Offline and online results.** Sections 4.1–4.4 cover the offline comparisons, ablations and analysis. Section 4.5 reports model sensitivity and deployment cost. Section 4.6 reports production A/B tests.
- **Implementation details.** Appendix B.1 traces a policy edit, B.2 describes the baselines, and B.4 gives prompt templates and design choices.

## Code and availability

The [implementation](code/README.md) includes the main DispatchEvolve workflow,
offline local bipartite matching, synthetic examples, test-set reporting and DPO
training tools. The example generates its inputs locally; experiments on other
inputs require an engine, replay data and model endpoints supplied by the user.

```bash
git clone https://github.com/dispatchevolve/DispatchEvolve.git
cd DispatchEvolve/code
uv sync --locked --extra dev
uv run python -m dispatchevolve.synthetic_demo
```

Use Python 3.12. See [main-experiment settings](code/README.md#paper-experiment-settings)
and [Critic training](code/docs/critic-training.md) for
configuration and training instructions.

- **Code license:** [Apache-2.0](code/LICENSE), with [third-party notices](code/THIRD_PARTY_NOTICES.md).
- **Project materials:** framework illustration and experimental summaries remain available on the [project page](https://dispatchevolve.github.io/).
- **Paper:** accepted at KDD 2027. The full text and appendix are not yet public.

Use [GitHub Issues](https://github.com/dispatchevolve/DispatchEvolve/issues) for public questions.

## Citation

```bibtex
@inproceedings{yuan2027dispatchevolve,
  title     = {{DispatchEvolve}: Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints},
  author    = {Yuan, Zirui and Lyu, Tengfei and Wan, Kai and Liu, Xu and Sun, Zhui and Lu, Zihao and Ma, Li and Liu, Hao},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {San Jose, CA, USA},
  doi       = {10.1145/3862868.3871475}
}
```

## Contact

- Zirui Yuan: [zyuan779@connect.hkust-gz.edu.cn](mailto:zyuan779@connect.hkust-gz.edu.cn)
- Tengfei Lyu: [tlyu077@connect.hkust-gz.edu.cn](mailto:tlyu077@connect.hkust-gz.edu.cn)
- Hao Liu (corresponding author): [liuh@ust.hk](mailto:liuh@ust.hk)
