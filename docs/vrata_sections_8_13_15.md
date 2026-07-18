# VRATA — Sections 8, 13, 15 (Draft)
### Owned by Person 4 — Orchestration, Baselines & Evaluation

---

## 8. Expected Contributions

**Contribution 1 — An end-to-end, working malicious-secure MPC pipeline for
censoring-aware fleet-wide Weibull MLE.**
The full multi-round Newton-Raphson loop was implemented and run against
real MASCOT (malicious-secure, dishonest-majority) computation across 3
simulated operators. The pipeline converges to β = 16.011091,
η = 9771.683954 in 9 iterations, matching an independently-computed
centralized MLE (β = 16.011445, η = 9771.684924) to within **0.0022%**
error on β and **0.00001%** on η. This confirms the core research claim:
exact, censoring-aware MLE can be reproduced under a malicious-secure MPC
protocol without any operator revealing raw data, at negligible accuracy
cost relative to centralized computation.

**Contribution 2 — Empirical cost characterization of malicious-secure MPC
under a genuinely multi-round protocol.**
Unlike single-round secure-aggregation approaches, VRATA's design requires
one full MPC round per Newton-Raphson iteration (3 secure aggregation
calls per iteration, for the score value and its two finite-difference
neighbors). Measured cost: 9 iterations, 27 total MPC calls, 2.29s
wall-clock, 1.7358 MB total data sent — approximately 0.19 MB and 0.25s
per Newton-Raphson round. This is the first concrete measurement (rather
than theoretical estimate) of what iterative, malicious-secure MLE
actually costs relative to the one-shot aggregation schemes discussed in
Section 3's research gap.

**Contribution 3 — A direct, apples-to-apples accuracy/cost comparison
against four cheaper alternatives.**
Local-only, federated-averaging, differential-privacy, and single-round
method-of-moments baselines were implemented against the same data and
measured against the same ground truth:

| Method | β error | Notes |
|---|---|---|
| Fleet MLE (real MPC) | 0.0022% | this work |
| DP (σ=0.1, best case) | 0.29% | ~130× worse than MPC at its best |
| Federated averaging | 14.9% | |
| Local-only (best operator) | 20.5% | no collaboration |
| Local-only (worst operator) | 54.6% | |
| Method of moments (naive) | 66.3% | ignores censoring entirely |
| DP (σ≥0.5) | 27–173% | breaks down unpredictably |

This directly answers the proposal's stated evaluation goal: quantifying
the accuracy/cost tradeoff of choosing exact malicious-secure MLE over
cheaper alternatives, rather than asserting it.

**Contribution 4 — Identification of two previously-undocumented
numerical fragilities in Newton-Raphson-via-finite-difference under
noisy or fixed-point aggregation.**
Both the DP baseline and the real-MPC driver initially diverged when
using the same finite-difference step size (h = 1e-5) that worked
correctly under noiseless plaintext aggregation. In both cases the root
cause was the same: a step size on the same order as the aggregation
noise floor (DP-injected noise in one case, MP-SPDZ's `sfix` fixed-point
quantization — empirically ~1e-5 — in the other) makes the finite-
difference derivative estimate dominated by noise rather than signal,
causing oscillation or outright divergence to negative β. This is a
generalizable finding for any Newton-Raphson MPC design using finite-
difference derivatives over noisy or fixed-point aggregated data, not
specific to this implementation.

**Contribution 5 (Partial / Optional Extension) — Containerized,
network-isolated deployment.**
A 3-container Docker deployment (genuinely separate network namespaces,
not simulated-on-one-host processes) was built and substantially
debugged: five distinct integration issues were identified and resolved
(coordination-mode address self-reporting failing across container
boundaries; a read-only volume mount conflicting with MASCOT's runtime
MAC-key generation; a YAML configuration defect; a container/network-
alias lifecycle bug causing stale containers to intercept new runs; and
stdout buffering masking retry behavior during diagnosis). A sixth issue
— an unresolved hang during cryptographic domain-parameter generation,
specific to the containerized runtime and not reproducible on bare
metal — was root-caused to the parameter-generation phase but not
resolved within the available time. This contribution is reported as
partial: the debugging trail itself demonstrates the specific
engineering challenges of moving simulated-party MPC to genuinely
isolated multi-host deployment, which is valuable information for any
follow-on work even though the deployment itself did not reach a
passing end-to-end run.

---

## 13. Future Scope

- **Resolve the Phase 4 containerization hang.** The root cause was
  narrowed to MP-SPDZ's cryptographic domain-parameter generation step
  inside the Docker runtime (confirmed not a networking, mount,
  configuration, or entropy-availability issue — `entropy_avail` was
  measured at a normal 256 on the host kernel). Follow-on work should
  instrument this step directly (e.g., strace/ltrace on the hung
  process, or testing an alternative container base image) rather than
  working around it at the orchestration layer as this project did.

- **Genuine multi-host deployment**, once containerization is resolved
  — running each simulated operator on physically or virtually separate
  machines, to validate that the measured communication costs (this
  work: 1.74 MB / 9 rounds on a single host's loopback-speed bridge
  network) hold under real inter-organization network latency and
  bandwidth constraints. The current results should be explicitly
  understood as a communication-cost lower bound, not a realistic
  cross-organization runtime estimate.

- **Persistent/long-running MPC sessions**, to amortize MASCOT's
  preprocessing cost across Newton-Raphson iterations instead of paying
  full per-round setup cost each time — directly relevant given
  Contribution 2's per-round cost measurements, and given that this
  project's own Phase 3 integration required working around a per-call
  recompilation inefficiency in the delivered MPC bridge code.

- **Robustifying Newton-Raphson under aggregation noise.** Contribution
  4 identified that naive finite-difference derivatives are fragile
  under both DP noise and MPC fixed-point quantization. Follow-on work
  could evaluate analytic (rather than finite-difference) score-function
  derivatives, or adaptive step-size selection based on measured
  aggregation noise, as a more principled fix than the fixed
  order-of-magnitude step-size increase used in this work.

- **Censoring-aware method-of-moments**, to give the method-of-moments
  baseline a fairer comparison — the naive version evaluated here
  (66.3% error) ignores censoring entirely, which likely accounts for
  most of its error relative to the MLE approaches; a Kaplan-Meier-
  moments version would isolate the "one-shot vs. iterative" cost/
  accuracy tradeoff more cleanly from the "handles censoring vs.
  doesn't" tradeoff.

- **Formal differential-privacy accounting.** The DP baseline in this
  work uses a fixed per-round noise scale without formal sensitivity
  bounds or privacy-budget composition across the full multi-round
  protocol — appropriate for illustrating the accuracy/privacy tradeoff
  curve, but not a rigorous (ε, δ)-DP guarantee. A follow-on effort
  could formalize this for a real deployment.

- All future-scope items from the original proposal (synthetic
  heterogeneous operator generation via Phase 2, mixed semi-
  honest/malicious-secure protocols, operator dropout handling,
  extension to additional reliability models) remain applicable and
  unaffected by this phase's findings.

---

## 15. Conclusion

This work implemented and empirically validated the core claim of
VRATA: that fleet-wide, censoring-aware Weibull reliability parameters
can be jointly estimated across multiple wind farm operators under a
malicious-secure MPC protocol, without any operator revealing raw
maintenance or failure data, at negligible cost to statistical accuracy.
A full multi-round Newton-Raphson MLE solver was orchestrated end-to-end
against real MASCOT secure computation — not simulated or estimated —
producing β and η estimates within 0.0022% of an independently computed
centralized ground truth, using 27 real secure-aggregation calls
totaling 1.74 MB of protocol traffic across 9 Newton-Raphson rounds.

Measured against four cheaper alternatives (local-only estimation,
federated averaging, differential privacy, and single-round method-of-
moments), the malicious-secure MPC approach was the only method to
achieve sub-0.01% accuracy; the next-best alternative (DP at its most
favorable noise setting) was still roughly two orders of magnitude less
accurate, and every alternative's error grew substantially, and in the
case of DP unpredictably, as conditions moved away from their best case.
This provides direct empirical support — not just a theoretical
argument — for the proposal's central premise: that the additional
complexity and overhead of malicious-secure, iterative MPC is justified
by the accuracy it preserves relative to cheaper, privacy-weaker, or
statistically-weaker alternatives.

Two further findings emerged during this work that were not anticipated
in the original proposal. First, Newton-Raphson via finite-difference
derivatives is numerically fragile under any source of per-query noise
in the aggregated sufficient statistics — whether from injected
differential privacy noise or from MPC's own fixed-point arithmetic
quantization — requiring deliberate step-size and convergence-tolerance
adjustments beyond what a noiseless implementation needs. Second,
migrating from simulated-party MPC (all parties as processes on one
host) to genuinely network-isolated multi-container deployment surfaced
a substantial and specific set of integration challenges — five of
which were identified and resolved, with a sixth, related to
cryptographic parameter generation inside the container runtime,
remaining open. This is itself a useful empirical finding: the gap
between "MPC protocol works" and "MPC protocol is deployable across
genuinely separate organizations" is nontrivial and worth accounting
for explicitly in any real-world VRATA deployment plan, rather than
assumed away.

Overall, the results validate VRATA's central hypothesis while also
surfacing concrete, previously undocumented engineering considerations
for anyone extending this work toward a production deployment.
