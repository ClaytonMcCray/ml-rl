# Guided Deep Neural Networks to Deep Reinforcement Learning (`ml-rl`)

A standalone, hands-on JupyterLab curriculum bridging **a 3-layer CPU MLP** (CS 7641) and **Sutton & Barto Chapter 4 (Dynamic Programming)** all the way to **Stanford DAWNBench 94% CIFAR-10 (`ResNet-9`)** and **Visual Deep RL on Atari Pong (`ALE/Pong-v5`)** — engineered for dual NVIDIA RTX 3090 GPUs.

Non-educational boilerplate (dataset preloading, vectorized GPU augmentation, gradient diagnostics, Atari wrappers, MP4 gameplay rendering, leaderboard plots, and immediate unit tests) is provided ready-to-run, while **10 focused `# TODO:` skeletons** (`ex_0_1`–`ex_7_2`) let you implement every core algorithm yourself.

---

## Quick Start

### 1. Environment & Jupyter Kernel
The `ml-rl` Conda environment (`environment.yml`) is already installed and registered as the **`Python (ml-rl)`** Jupyter kernel.

If you ever need to recreate it on another machine:
```bash
conda env create -f environment.yml
conda run -n ml-rl python -m ipykernel install --user --name ml-rl --display-name "Python (ml-rl)"
```

### 2. Opening the Notebook
- **Option A (Existing `jupyter_server`)**: Open [`deep_nn_to_deep_rl.ipynb`](deep_nn_to_deep_rl.ipynb) in your running JupyterLab instance and select the **`Python (ml-rl)`** kernel from the top-right kernel picker.
- **Option B (Dedicated JupyterLab session)**:
  ```bash
  conda activate ml-rl
  jupyter lab deep_nn_to_deep_rl.ipynb
  ```

### 3. Socratic AI Tutor Companion
[`AGENTS.md`](AGENTS.md) configures an AI assistant pane as a **Socratic tutor** for this notebook: it checks tensor shapes and mathematical invariants, helps debug subtle RL/PyTorch pitfalls, and avoids spoiling `ex_0_1`–`ex_7_2` unless you explicitly ask for the solution.

---

## Curriculum Roadmap

| Module | Topic | Exercises | Key Concepts |
| :---: | :--- | :--- | :--- |
| **0** | **GPU Systems Primer** | `ex_0_1` | GDDR6X VRAM vs. PCIe, pinned memory, `torch.cuda.synchronize()`, Ampere `TF32` vs. `bfloat16` |
| **1** | **Vision Baseline (CIFAR-10)** | `ex_1_1` | Flattening parameter explosion, GPU-resident datasets, overfitting wall (~54%) |
| **2** | **The Depth Trap** | `ex_2_1` | ReLU variance propagation, Kaiming init, from-scratch `ManualBatchNorm2d` (biased vs. unbiased variance) |
| **3** | **Residual Networks (`ResNet`)** | `ex_3_1` | Identity & `1×1` projection shortcuts, additive gradient superhighway, Plain vs. ResNet gradient norms |
| **4** | **Stanford DAWNBench Showdown** | `ex_4_1` | David Page's `ResNet-9`, `OneCycleLR`, selective weight decay, `bfloat16` autocast, dual-GPU tradeoffs |
| **5** | **Ch. 4 DP $\to$ Model-Free RL** | `ex_5_1` | $V^*(s)$ vs. $Q^*(s,a)$, `terminated` vs. `truncated`, exact Value Iteration vs. Tabular Q-Learning (`CliffWalking-v1`) |
| **6** | **Double DQN & the Deadly Triad** | `ex_6_1`, `ex_6_2` | Experience Replay (`uint8` VRAM math), frozen target network + `torch.no_grad()`, Double DQN (`CartPole-v1`) |
| **7** | **Capstone: Atari Pong from Pixels** | `ex_7_1`, `ex_7_2` | 4-frame Markov stacking, Dueling Q-heads, no BatchNorm, `TF32/FP32` vs. `BF16` precision, C++ `AtariVectorEnv` (`NEXT_STEP` autoreset) + MP4 replay |

---

## Verified Dual RTX 3090 Benchmarks

All reference solutions were verified end-to-end on `cuda:0` (NVIDIA GeForce RTX 3090, PyTorch `2.14.1+cu126`):

| Benchmark | Historical Reference | Your Implementation (Verified) | Runtime (`cuda:0`) |
| :--- | :--- | :--- | :---: |
| `4096×4096` Matmul (`ex_0_1`) | FP32 (`TF32`): `4.17 ms` | `bfloat16`: **`2.33 ms`** (**1.79× speedup**) | `< 1 s` |
| **CIFAR-10** Shallow MLP (`ex_1_1`) | ~54% baseline | **54.14%** test acc (`83.57%` train) | `1.6 s` |
| **CIFAR-10** DAWNBench (`ex_4_1`) | Stanford DAWNBench Target: **94.0%** | **94.24%** single-crop / **94.58%** flip-TTA | `111.6 s` |
| **`CliffWalking-v1`** (`ex_5_1`) | Ch. 4 Value Iteration: `-13` | `max \|V_q - V*\| = 0.000094`, return **-13** | `< 0.2 s` |
| **`CartPole-v1`** (`ex_6_1`, `ex_6_2`) | Max score: `500` | **480.2 / 500** 20-ep moving avg | `29.9 s` |
| **`ALE/Pong-v5`** (`ex_7_1`, `ex_7_2`) | Random `-20.7` · Human `+9.3` · *Nature* DQN `+18.9` | Train `best20` **+17.55** · 5-ep eval **+20.00** (`[20, 19, 20, 20, 21]`) | `402.8 s` |

---

## Repository Layout

```text
.
├── deep_nn_to_deep_rl.ipynb   # Main serial guided tutorial notebook (Python (ml-rl) kernel)
├── environment.yml            # Reproducible Conda + PyTorch cu126 / Gymnasium / ALE environment
├── AGENTS.md                  # Socratic AI tutor instructions & per-exercise diagnostics
├── README.md                  # Setup guide, curriculum roadmap, and verified benchmarks
└── .gitignore                 # Ignores downloaded data/, checkpoints/, videos/, and *.mp4
```
