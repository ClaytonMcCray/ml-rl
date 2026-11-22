# Deep Neural Networks & Reinforcement Learning — Winter Break Lab Course (`ml-rl`)

A self-contained, GPU-accelerated **10-notebook hands-on curriculum** engineered for dual NVIDIA RTX 3090 GPUs, designed as a rigorous Winter Break substitute for **Georgia Tech OMSCS CS 7643 (Deep Learning)** and **OMSCS CS 7642 (Reinforcement Learning)** paired 1-to-1 with **Sutton & Barto's *Reinforcement Learning: An Introduction* (2nd ed.)**.

Every dataset loader, vectorized GPU augmentation pipeline, gradient/Bellman diagnostic, Atari & Box2D wrapper, MP4 gameplay renderer, and deterministic unit test is ready to run out of the box — leaving **27 focused `# TODO:` coding exercises (`ex_01_1`–`ex_10_3`)** where you derive and build every core algorithm from first principles.

---

## Quickstart

### 1. Opening the Notebooks (`Python (ml-rl)` Kernel)
- **Option A — Running `jupyter_server` / JupyterLab**: Open `/home/clayton/projects/ml-rl` in your active JupyterLab session, start with [`01_gpu_autograd_and_optimizers.ipynb`](01_gpu_autograd_and_optimizers.ipynb), and select **`Python (ml-rl)`** in the top-right kernel picker.
- **Option B — Launch a Fresh JupyterLab Session**:
  ```bash
  conda activate ml-rl
  jupyter lab
  ```
- **Recreating the Environment (if ever needed)**:
  ```bash
  conda env create -f environment.yml
  conda run -n ml-rl python -m ipykernel install --user --name ml-rl --display-name "Python (ml-rl)"
  ```

### 2. Socratic AI Tutor Companion
[`AGENTS.md`](AGENTS.md) configures your AI companion pane as a **strict Socratic tutor** across all 10 notebooks and 27 exercises: it guides you via tensor shapes, Bellman equations, and edge-case diagnostics without spoiling solutions unless you explicitly ask.

---

## Total Study Budget (~77–97 Hours Total)

- **Hands-On Lab Coding, Debugging & GPU Experiments**: **~52–62 hours** across **10 standalone notebooks** and **27 exercises (`ex_01_1`–`ex_10_3`)**
  - **Part I — Deep Neural Networks (OMSCS CS 7643 Core)**: Notebooks `01`–`04` (*12 exercises, ~21–26 lab hrs*)
  - **Part II — Reinforcement Learning (OMSCS CS 7642 Core)**: Notebooks `05`–`10` (*15 exercises, ~31–36 lab hrs*)
- **Paired Textbook Reading**: **~25–35 hours** across **Sutton & Barto Chapters 1, 3, 4, 5, 6, 9, 10, 11.3, and 13**

---

## 10-Notebook Syllabus & Reading Checkpoints

| # | Notebook | OMSCS Scope / Reading Checkpoint | Exercises | Core Implementations & Concepts | Est. Lab Hours |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **01** | [`01_gpu_autograd_and_optimizers.ipynb`](01_gpu_autograd_and_optimizers.ipynb) | **CS 7643** · Autodiff & Optimizers | `ex_01_1`–`ex_01_4` | Async CUDA timing (`TF32` vs `BF16`), hand-derived reverse-mode autodiff (VJPs + `float64` finite-diff check), decoupled `ManualAdamW`, CIFAR-10 `ShallowMLP` | ~5–6 hrs |
| **02** | [`02_depth_init_norm_and_resnets.ipynb`](02_depth_init_norm_and_resnets.ipynb) | **CS 7643** · Init, Norm & ResNets | `ex_02_1`–`ex_02_3` | Kaiming init, from-scratch `ManualBatchNorm2d` vs batch-independent `ManualLayerNorm`, `ResidualBlock`, He et al. Fig. 6 `Plain-44` vs `ResNet-44` showdown | ~5–6 hrs |
| **03** | [`03_dawnbench_competition_resnet9.ipynb`](03_dawnbench_competition_resnet9.ipynb) | **CS 7643** · Modern ConvNets | `ex_03_1`–`ex_03_2` | From-scratch Label Smoothing, vectorized GPU Cutout, David Page's `ResNet-9`, per-batch `OneCycleLR` super-convergence beating DAWNBench **94.0%** | ~5–6 hrs |
| **04** | [`04_attention_and_transformers.ipynb`](04_attention_and_transformers.ipynb) | **CS 7643** · Self-Attention & ViT | `ex_04_1`–`ex_04_3` | Manual Scaled Dot-Product & Multi-Head Attention (bidirectional + causal gradient isolation), `PreNormTransformerBlock`, `TinyViT` `[CLS]` attention & CNN vs ViT showdown | ~6–8 hrs |
| **05** | [`05_mdps_and_dynamic_programming.ipynb`](05_mdps_and_dynamic_programming.ipynb) | **Read S&B Ch. 1, 3, 4 first** | `ex_05_1`–`ex_05_2` | Bellman operators $T^\pi, T^*$, $\gamma$-contraction, Policy Iteration, Value Iteration & Generalized Policy Iteration (`FrozenLake-v1` 4×4/8×8, `CliffWalking-v1`) | ~4–5 hrs |
| **06** | [`06_monte_carlo_and_off_policy_is.ipynb`](06_monte_carlo_and_off_policy_is.ipynb) | **Read S&B Ch. 5 first** | `ex_06_1`–`ex_06_2` | First-visit $\epsilon$-soft On-Policy MC Control (`Blackjack-v1`, S&B Fig. 5.2), Ordinary vs Weighted Importance Sampling variance showdown (S&B Fig. 5.3) | ~5–6 hrs |
| **07** | [`07_td_sarsa_qlearning_and_double_q.ipynb`](07_td_sarsa_qlearning_and_double_q.ipynb) | **Read S&B Ch. 6 first** | `ex_07_1`–`ex_07_2` | On-policy SARSA vs off-policy Q-Learning on `CliffWalking-v1` (S&B Ex. 6.6), Jensen's inequality maximization bias & Double Q-Learning (S&B Fig. 6.5) | ~5–6 hrs |
| **08** | [`08_linear_fa_and_the_deadly_triad.ipynb`](08_linear_fa_and_the_deadly_triad.ipynb) | **Read S&B Ch. 9, 10, 11.3 first** | `ex_08_1`–`ex_08_2` | Sparse multi-grid `TileCoder` + Semi-Gradient SARSA on `MountainCar-v0` (S&B Fig. 10.1), Baird's 7-Star Counterexample off-policy TD divergence (S&B Fig. 11.2) | ~5–6 hrs |
| **09** | [`09_deep_q_networks_atari_pong.ipynb`](09_deep_q_networks_atari_pong.ipynb) | **CS 7642** · *Nature* 2015 Deep Q-RL | `ex_09_1`–`ex_09_4` | `uint8` `GPUReplayBuffer`, Double DQN (`CartPole-v1`), BN-free `ResidualDuelingDQN`, `FP32/TF32` vs `BF16` Q-value precision, C++ `AtariVectorEnv` **`ALE/Pong-v5`** + MP4 | ~6–7 hrs |
| **10** | [`10_policy_gradients_ppo_lunarlander.ipynb`](10_policy_gradients_ppo_lunarlander.ipynb) | **Read S&B Ch. 13 first** · PPO Capstone | `ex_10_1`–`ex_10_3` | REINFORCE with learned baseline (`CartPole-v1`), truncated-aware `GAE-λ`, `GaussianActorCritic` + Clipped PPO solving **`LunarLanderContinuous-v3`** + MP4 | ~6–8 hrs |

---

## Verified NVIDIA RTX 3090 Benchmarks & Wall-Clock Runtimes

Every exercise and training harness has been verified end-to-end on this workstation (`NVIDIA GeForce RTX 3090`, PyTorch `2.14.1+cu126`, Gymnasium `1.4.0`):

| Notebook & Exercises | Benchmark / Experiment | Verified Result | RTX 3090 Runtime |
| :--- | :--- | :--- | :---: |
| **`01`** (`ex_01_1`–`ex_01_4`) | `4096×4096` Matmul · `float64` VJP · `ManualAdamW` · CIFAR-10 `ShallowMLP` | `4.12 ms` (`TF32`) vs `2.22 ms` (`BF16`, **1.86×**) · FD err `5.08e-11` · AdamW diff `2.98e-8` · MLP **54.14%** test (`83.08%` train) | `1.67 s` *(MLP)* |
| **`02`** (`ex_02_1`–`ex_02_3`) | `ManualBatchNorm2d` & `ManualLayerNorm` · Depth-44 Degradation Showdown | Exact PyTorch parity (`atol=1e-5`) · `Plain-44+BN` **62.54%** vs **`ResNet-44` 83.05%** (**+20.51%** from skip connections) | `113.7 s` |
| **`03`** (`ex_03_1`–`ex_03_2`) | Label Smoothing + GPU Cutout · Stanford DAWNBench `ResNet-9` (28 epochs) | Loss parity `atol=1e-6` · **`ResNet-9` 94.35% single-crop / 94.60% flip-TTA** *(beats DAWNBench 94.0%)* | `112.5 s` |
| **`04`** (`ex_04_1`–`ex_04_3`) | Manual SDPA + Causal Masking · CIFAR-10 `TinyViT` (40 epochs) | `0.0` future causal grad · **`TinyViT` 82.82%** *(vs `54.14%` MLP & `94.35%` `ResNet-9` inductive bias comparison)* | `192.1 s` |
| **`05`** (`ex_05_1`–`ex_05_2`) | Policy Iteration & Value Iteration (`FrozenLake-v1` 4×4/8×8, `CliffWalking-v1`) | Slippery 4×4 `Q*(4, Left) = 0.5585` (wall-aiming) · 8×8 `\|V_pi - V_vi\| = 7.39e-12` · Cliff `V*(36) = -13.0` | `1.5 s` |
| **`06`** (`ex_06_1`–`ex_06_2`) | `Blackjack-v1` On-Policy MC (300k eps) & Off-Policy IS (`(13, 2, 1)`, S&B Fig. 5.2–5.3) | Optimal usable/non-usable ace surfaces · Ep-1 MSE `15.81` (Ordinary IS) vs **`0.26`** (Weighted IS) | `7.5 s` + `5.0 s` |
| **`07`** (`ex_07_1`–`ex_07_2`) | `CliffWalking-v1` SARSA vs Q-Learning & Maximization Bias (S&B Ex. 6.6 & Fig. 6.5) | SARSA greedy `-17` (online `-23.7`) vs Q `-13` (online `-41.2`) · Ep-30 Left `93.3%` (Q) vs **`17.3%`** (Double-Q) | `1.7 s` |
| **`08`** (`ex_08_1`–`ex_08_2`) | `MountainCar-v0` Tile Coding (500 eps) & Baird's 7-Star Counterexample (S&B Fig. 10.1 & 11.2) | Solved in **`117.9` mean eval steps** · Off-policy semi-gradient TD diverges to `\|\|w_1000\|\|_2 = 447.4` | `2.8 s` + `0.1 s` |
| **`09`** (`ex_09_1`–`ex_09_4`) | `CartPole-v1` Double DQN & **`ALE/Pong-v5`** Residual Dueling Double DQN (560k steps) | CartPole **`480.2 / 500`** · Atari Pong 5-ep eval **`+20.00 / +21.0`** *(beats Nature 2015 Human `+9.3` & DQN `+18.9`)* | `30.3 s` + `402.8 s` |
| **`10`** (`ex_10_1`–`ex_10_3`) | `CartPole-v1` REINFORCE ± Baseline & **`LunarLanderContinuous-v3`** Clipped PPO | REINFORCE `154.3` vs `+Baseline` **`491.9`** · LunarLander 10-ep deterministic eval **`+266.9`** *(beats OMSCS `+200` Solved)* | `16.4 s` + `81.9 s` |

---

## Repository Layout

```text
.
├── 01_gpu_autograd_and_optimizers.ipynb        # Part I (1/4): GPU Tensor Cores, manual VJP backprop, AdamW, ShallowMLP
├── 02_depth_init_norm_and_resnets.ipynb        # Part I (2/4): Kaiming init, BatchNorm2d vs LayerNorm, ResNet-44 degradation
├── 03_dawnbench_competition_resnet9.ipynb      # Part I (3/4): Label smoothing, GPU Cutout, DAWNBench 94%+ ResNet-9
├── 04_attention_and_transformers.ipynb         # Part I (4/4): Manual SDPA, Pre-Norm Transformer, TinyViT on CIFAR-10
├── 05_mdps_and_dynamic_programming.ipynb       # Part II (1/6): S&B Ch. 1, 3, 4 — Policy & Value Iteration
├── 06_monte_carlo_and_off_policy_is.ipynb      # Part II (2/6): S&B Ch. 5 — Blackjack MC Control & Importance Sampling
├── 07_td_sarsa_qlearning_and_double_q.ipynb    # Part II (3/6): S&B Ch. 6 — SARSA, Q-Learning & Double Q-Learning
├── 08_linear_fa_and_the_deadly_triad.ipynb     # Part II (4/6): S&B Ch. 9, 10, 11.3 — Tile Coding & Baird's Counterexample
├── 09_deep_q_networks_atari_pong.ipynb         # Part II (5/6): GPU Replay, Double DQN & Atari Pong Residual Dueling DQN
├── 10_policy_gradients_ppo_lunarlander.ipynb   # Part II (6/6): S&B Ch. 13 — REINFORCE, GAE-λ & Continuous PPO LunarLander
├── environment.yml                             # Reproducible Conda + PyTorch cu126 / Gymnasium / ALE / Box2D spec
├── AGENTS.md                                   # Socratic AI tutor rules, invariants & bug diagnostics for ex_01_1..ex_10_3
├── README.md                                   # Syllabus, reading checkpoints & verified RTX 3090 benchmarks
└── .gitignore                                  # Ignores data/, checkpoints/, videos/, and *.mp4 artifacts
```
