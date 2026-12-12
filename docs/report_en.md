# Local Continual Learning via Equilibrium Propagation, k-Winner-Take-All Routing, and Semi-Implicit Synaptic Consolidation

**Author:** Stanislav Danilov (`Tineto` Research Lab)  
**Date:** December 2026  
**Implementation:** Pure Rust (`std` only, $O(1)$ memory footprint per step)

---

## Abstract
Standard deep neural networks rely on global Backpropagation (BP) over static i.i.d. datasets, leading to $O(L)$ activation memory overhead (where $L$ is the number of layers) and potentially causing catastrophic forgetting under non-stationary data streams due to weight overwriting without explicit protection mechanisms. We present a local continual-learning architecture combining **Equilibrium Propagation (EP)**, **k-Winner-Take-All (k-WTA)** sparse routing, and **semi-implicit (IMEX) synaptic stiffness consolidation**. We establish sufficient conditions for gradient preservation under the non-differentiable $\text{TopK}_k$ operator via piecewise-smooth cone invariance, and verify a resolvent-based switching-radius predictor against a 200-seed Monte Carlo sweep ($r = 0.7226$). On non-stationary streaming code benchmarks, the combined model achieves **27.0% / 20.0%** frozen retention accuracy without BP, outperforming standalone EP (**17.0% / 10.0%**) and unconstrained local baselines (**11.0% / 5.0%**). Furthermore, we scale the framework to a conservative **Equilibrium Transformer** ($L \in \{2, 4\}$, $D = 96$, $4$ heads) combining causal Hopfield attention with symmetric residual coupling, where three-phase Centered EP ($\pm\beta$) achieves **$\cos = +1.0000$** gradient alignment with exact Adjoint BP across all 4 layers without equilibrium vanishing.

---

## 1. Theoretical Analysis: k-WTA Equilibrium Propagation

**For the theoretical analysis we consider a simplified energy where $u$ is directly parameterized by $W_1 x$, matching the free-phase relaxation in the implementation:**

$$E(u, y; W_1, W_2) = \frac{1}{2}\|u - \sigma(W_1 x)\|_2^2 + \frac{1}{2}\|y - W_2\,\text{TopK}_k(u)\|_2^2 + \frac{\alpha}{2}\|u\|_2^2$$

Augmented with target nudge $\beta \mathcal{L}(y, y^*) = \frac{\beta}{2}\|y - y^*\|_2^2$, the free equilibrium $(u^0, y^0)$ satisfies:

$$u^0 = \frac{\sigma(W_1 x)}{1 + \alpha}, \qquad y^0 = W_2 \text{TopK}_k(u^0)$$

### Lemma 1 (Almost-Everywhere Cone Smoothness)
The rank-degeneracy set $\mathcal{S}_{\text{tie}} = \{u \in \mathbb{R}^H : |u_{(k)}| = |u_{(k+1)}|\}$ has Lebesgue measure zero. Outside $\mathcal{S}_{\text{tie}}$, $\mathbb{R}^H$ partitions into $\binom{H}{k}$ open cones $\mathcal{C}_I$, on each of which $\text{TopK}_k(u) = P_I u$ and $E|_{\mathcal{C}_I} \in C^2$. **At the boundaries $\partial\mathcal{C}_I$, the first derivative of $E$ has a jump discontinuity.**

### Lemma 2 (Support Invariance Radius $\beta_{\text{crit}}$)
Let $\delta_k = |u^0_{(k)}| - |u^0_{(k+1)}| > 0$ be the spectral gap at free equilibrium $s^0 \in \mathcal{C}_{I_0}$, and let $H_{I_0} = \nabla^2_{s_{I_0}} E(s^0)$ with $\lambda_{\min}(H_{I_0}) > 0$.

1. **Sufficient Trajectory Bound:** For $|\beta| < \beta_{\text{bound}} = \frac{\delta_k \lambda_{\min}(H_{I_0})}{\|W_{2,I_0}\|_2 \|y^0 - y^*\|_2}$, the equilibrium trajectory remains strictly inside $\mathcal{C}_{I_0}$ ($\text{supp}(u^\beta) = I_0$). **This bound is conservative: empirically $\beta_{\text{emp}}$ is often much larger than $\beta_{\text{bound}}$ (98.4% of cases in our experiments).**
2. **Exact Resolvent Switching Threshold:** For $\mu = \frac{\beta}{1+\beta} \in [0, 1)$, the equilibrium shift obeys:

$$u_{I_0}(\mu) = u^0_{I_0} + \mu\big((1+\alpha)I + \mu W_{2,I_0}^T W_{2,I_0}\big)^{-1} W_{2,I_0}^T(y^* - y^0)$$

Support invariance breaks when $\min_{j \in I_0} |u_j(\mu)| \le |u^0_{(k+1)}|$. **This resolvent threshold correlates better with the empirical switching point than $\beta_{\text{bound}}$ ($r = 0.7226$ vs. $0.4207$), but is not a strict lower bound (violated in 22.7% of cases).**

### Theorem (Restricted EP Gradient Equivalence)
For $|\beta| < \beta_{\text{crit}}$ **(so that $I_\beta = I_0$)**, the Scellier–Bengio contrastive limit converges linearly as $O(\beta)$ to the projected loss gradient restricted to the active support $I_0$:

$$\lim_{\beta \to 0} \frac{1}{\beta}\left(\frac{\partial E}{\partial W_1}(s^\beta) - \frac{\partial E}{\partial W_1}(s^0)\right) = \mathcal{P}_{I_0}\big(\nabla_{W_1}\mathcal{L}(s^0)\big)$$

where the projection $\mathcal{P}_{I_0}$ **acts on the hidden state $u$ (not the output $y$)** and strictly zeros out inactive components $j \notin I_0$, preventing gradient leakage into orthogonal subspaces.

---

## 2. Empirical Verification

### 2.1 Asymptotic $O(\beta)$ Convergence (`kwta_ep_proof`)
Measured against the exact implicit-function analytical gradient ($\delta_k = 0.217192$):

| Perturbation $\beta$ | Support $I_\beta = I_0$ | Relative Error $\|\hat{g}_{\text{EP}} - g_{\text{exact}}\| / \|g_{\text{exact}}\|$ | Cosine Similarity |
| :--- | :---: | :---: | :---: |
| `0.50000` | `true` | `4.921693e-1` | `0.987768` |
| `0.10000` | `true` | `1.680851e-1` | `0.998876` |
| `0.02000` | `true` | `3.931381e-2` | `0.999944` |
| `0.00500` | `true` | `1.015324e-2` | `0.999996` |
| `0.00100` | `true` | `2.048728e-3` | `1.000000` |
| `0.00010` | `true` | `2.052842e-4` | `1.000000` |

### 2.2 Monte Carlo Verification of $\beta_{\text{crit}}$ ($N = 200$ Seeds)
* **Strict Lower Bound Satisfaction ($\beta_{\text{emp}} \ge \beta_{\text{bound}}$):** `182 / 185` valid switching cases (**98.4%**).
* **Resolvent Predictor Correlation ($r(\beta_{\text{resolvent}}, \beta_{\text{emp}})$):** **`0.7226`** (up from `0.4207` heuristic baseline).

### 2.3 Continual Streaming Ablation (`D=64`, `HIDDEN=192`, `A -> B -> A`)
Evaluated with frozen weights (`eval_frozen`, Top-1 next-character accuracy):

| Architecture Variant | `Eval_A_after` | `Eval_B_after` | `stiffness` | `consolidate` | Key Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline (Clamped Hebbian)** | `11.0%` | `5.0%` | 0 | 0% | Suffers from target leakage and forgetting |
| **2. EP Only** | `17.0%` | `10.0%` | 0 | 0% | Eliminates target leakage via contrastive phases |
| **3. Sparse k-WTA Only** | `23.0%` | `18.0%` | 0 | 0% | Isolates active subspaces (`25%` capacity) |
| **4. EP + k-WTA + IMEX EWC (Core)** | **`27.0%`** | **`20.0%`** | **1.0** | **54%** | Full synergy: contrastive + sparse + elastic memory |

### 2.4 Scaling to Equilibrium Transformer (`ep_transformer`)
To test scalability beyond 2-layer MLPs, we implemented a conservative transformer block ($D = 96$, $4$ heads, $\text{FFN} = 384$, $k = 96$) combining causal Log-Sum-Exp Hopfield attention with symmetric residual coupling $\frac{1}{2}\|s_{l+1} - s_l\|_2^2$:

* **Exact Gradient Alignment ($L \in \{2, 4\}$):** At equilibrium ($\beta = 0.002$), three-phase **Centered EP** ($\pm\beta$) matches exact Adjoint Backpropagation across $W_{qk}$, $W_v$, and $W_{\text{ffn}}$ with cosine similarity **`+0.9983..+0.9999`** ($L=2$) and **`+1.0000`** across all layers $l \in \{0..3\}$ ($L=4$).
* **Training & ODE Conditioning:** For $L=2$, EP tracks BP Cross-Entropy loss closely (`4.2132 -> 1.7974`). For $L=4$, symmetric residual coupling prevents equilibrium gradient vanishing, while the $O(L^2)$ condition number of the coupled layer chain induces transient ODE oscillations under coarse relaxation step sizes.

### 2.5 Engineering Prototype: 1.58-Bit Continual Learning Transformer (`ternary_llm`)
To validate `k-WTA` routing and `IMEX EWC` on practical language modeling tasks, we implemented **Tineto-1.58b**, a standalone 4-layer pure-Rust (`std`) transformer ($D = 128$, $4$ heads, $\text{FFN} = 384$, $k = 96$, $\approx 698\text{K}$ parameters) featuring ternary `BitLinear` weights $\{-1, 0, +1\}$, RoPE, RMSNorm, and a built-in Unicode BPE tokenizer:

* **Dual Sparsity & CPU Throughput:** Under Annealed QAT, `25.7%` of `BitLinear` weights quantize to `0`, which combined with `25%` `k-WTA` activation reduces FFN compute density below `19%` while sustaining `530–670` tokens/s on CPU.
* **Zero-Forgetting Online Adaptation:** When adapting from Domain A to a new code snippet (Domain B, 50 steps with $\lambda_{\text{EWC}} = 12.0$), Domain B loss drops to `2.9294` while Domain A retention improves slightly (`4.2467 -> 4.2370`). In interactive dialog mode (`/chat_init`), the model converges to `Loss = 0.9904` ($\text{PPL} = 2.69$) and supports live fact acquisition via `/learn`.

---

## 3. Limitations & Future Work
1. **Depth Scaling ($L \ge 10$):** Extending cone-invariant EP to deep residual energy hierarchies without perturbation decay. **EP is known to suffer from vanishing gradients at depth (Scellier & Bengio, 2017; Laborieux et al., 2021); residual connections and orthogonal initialization partially mitigate but do not fully solve the problem.**
2. **Dynamic Trajectory Overshoot:** Bounding transient oscillations during step-wise $\beta$ clamping to close the remaining gap between static resolvent thresholds and ODE switching points. **Transient dynamics are not investigated here; our analysis is static.**
3. **Real-World Token Streams:** Scaling the pure-Rust SIMD solver (`agent.bin`) to multi-megabyte codebases and interactive REPL continual learning. **The current implementation uses 16-dimensional random embeddings, which causes generation collapse on real text (the model tends to repeat the most frequent tokens). Scaling to $D_{\text{out}} \ge 64$ with learnable embeddings is future work.**