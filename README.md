# Compute savings of early-exit networks under distribution shift

> How do the compute savings of an early-exit network with label-free risk control change when a distribution shift occurs, also considering an adaptation phase?


My main result is negative. At severity 3, most of the drop in savings occurs even with the original threshold.\
After recalibration at severity 3, I keep **59%** of clean savings on CIFAR-10 and **53%** on CIFAR-100.\
Offline head adaptation needs about **86,000** and **1.6 million** more inputs to pay for itself.\
At severity 3, online maps roughly break even with the controller over **30,000** shifted inputs. The difference is uncertain.

## What I applied

- **Fast yet Safe** controls disagreement with exit 9 offline. I set the risk limit ε to 5% and the failure probability bound δ to 10%.
- **UCB-WSR** gives me an upper bound on risk for each threshold λ.
- **Fixed-sequence testing** checks thresholds in a preset order. I stop at the first failed test and keep the last certified λ.
- **Self-distillation** trains the heads on labels and exit 9’s class probabilities.
- **Online audits** check random early predictions against exit 9 so I can update λ.
- **Vector scaling** learns a scale and bias per class and intermediate exit.

I calibrate and adapt without target labels. With the model, score function, threshold grid and test order fixed in advance, the probability of selecting a threshold with true risk above ε is at most δ over random calibration samples drawn i.i.d. from the target distribution.

## What I did

I trained **24 nine-exit ResNet-20 models** on CIFAR-10 and CIFAR-100. I used four regimes and three seeds per dataset. I compared exit rules on the same saved logits.

- **Offline**, I kept λ fixed, recalibrated it or adapted the heads before recalibration on CIFAR-C. I also tested natural shift on CIFAR-10.1.
- **Online**, I compared the controller with logit maps and with a static cost-aware score learned on clean validation data.
- **Costs** include the backbone up to the chosen exit, all visited heads, extra steps to exit 9 for audits or adaptation, and the main forward and backward operations of each fit.

### Architecture

I simulate stopping at the first score above λ. My default score is the largest softmax probability. If no score exceeds λ, I use the original classifier at exit 9.

![Nine-exit ResNet-20 with the shapes and classifiers at each stage](docs/architecture/resnet20.svg)

![Residual block with the main path, identity shortcut and option A at stage transitions](docs/architecture/basic-block.svg)

## Key results

I measure the fraction of multiply-accumulate operations (MACs) saved against a plain ResNet-20. The retained share is shifted savings divided by clean savings.

| Offline at severity 3 | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Clean savings | 52.6% | 23.1% |
| Savings at fixed λ | 38.6% | 13.4% |
| Disagreement at fixed λ | 8.6% | 5.5% |
| Savings after recalibration | 31.1% | 12.3% |
| Clean savings retained | 59% | 53% |
| Harmful share, clean → recalibrated | 62% → 45% | 31% → 20% |
| Extra inputs to repay head adaptation | ≈86,000 | ≈1.6 million |

The harmful share is the fraction of disagreements where only the early exit is wrong. I estimate payback on three matched splits by dividing the mean extra cost by the mean gain per input. This assumes the gain lasts.

| Net savings vs. controller (percentage points) | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Static cost-aware score before shift | +0.64 | +2.02 |
| Maps over 30,000 shifted inputs, severity 3 | +0.03 | +0.23 |
| Maps over 30,000 shifted inputs, severity 5 | +1.70 | +1.20 |

For maps, both 95% bootstrap intervals include zero at severity 3 and stay above zero at severity 5. The static score already helps before the shift.

## Figures

- [Figure 1 · Offline savings](docs/figures/fig1_savings_by_method.png) separates the drop at fixed λ from the effect of recalibration. The purple curve adds the paired adaptation gain on three splits to the recalibrated mean on five.
- [Figure 2 · Disagreements](docs/figures/fig2_consistency_decomposition.png) shows when early exits hurt, help or leave both predictions wrong. Only this diagnosis and accuracy need test labels.
- [Figure 3 · Online stream](docs/figures/fig3_online_step_shift.png) shows why the last 10,000 inputs miss the early audit costs at severity 3.

## Limits

- I tested one architecture, synthetic shifts and one small natural shift.
- I estimated theoretical MACs. Scoring, map inference, holdout checks and optimizer overhead are excluded. Latency is unmeasured.
- Risk measures disagreement with exit 9. Both exits can agree on a wrong answer. The controller tracks ε without an online certificate.
- The maps know when the shift starts (oracle). I tested 30,000 shifted inputs without a sensitivity study of online hyperparameters.
- I sampled with replacement. The last window is separate from fitting if fitting ends before the pool switch at step 25,000.

## Reproduce

Run from the repository root. Both summaries use saved results only.

```bash
conda create -n eesavings python=3.11
conda activate eesavings
pip install -e .
python scripts/02_offline/summarize_offline.py
python scripts/03_online/summarize_online.py
```

For a full run, use a fresh checkout. Torchvision downloads CIFAR-10 and CIFAR-100.

- Extract [CIFAR-10-C](https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1) and [CIFAR-100-C](https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1) into `data/CIFAR-10-C/` and `data/CIFAR-100-C/`.
- Put [cifar10.1_v6_data.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy) in `data/cifar10.1/`.

```bash
# 1. Train and export
python scripts/01_setup/train_multiexit.py
python scripts/01_setup/export_outputs.py
# 2. Offline
python scripts/02_offline/run_offline.py
python scripts/02_offline/cifar101.py
# 3. Online
python scripts/03_online/run_online.py
# 4. Figures
python scripts/04_figures/make_figures.py
```

This overwrites the tables and plots. GPU nondeterminism, device differences and changes in batch order can affect retraining.

## Layout

- `src/eesavings/` holds the models and methods.
- `scripts/` runs steps 01–04 and the summaries.
- `results/` holds four tables.
- `docs/` holds plots and diagrams.
- `data/` and `outputs/` hold local datasets, checkpoints and predictions.

## References

The main reference for this project is [Fast yet Safe](https://github.com/metodj/RC-EENN) by Jazbec et al. I reused their softmax and UCB-WSR implementations for label-free risk control.

For the ResNet-20 backbone, I adapted the residual blocks, option A shortcuts and He initialization from [Idelbayev’s implementation](https://github.com/akamaster/pytorch_resnet_cifar10/blob/master/resnet.py).

I based the joint, disjoint and mixed training strategies on [Kubaty et al.](https://proceedings.mlr.press/v267/kubaty25a.html) and added a variant with self-distillation.

## My contribution and use of AI

I was responsible for the scientific reasoning behind this project. I formulated the research question, chose the methods and designed the experiments. I decided how to evaluate the results, interpreted them and drew the conclusions.

Throughout every stage of the project, I worked with AI assistants to brainstorm and evaluate candidate methods or implementations that I did not know. I asked them to explain those methods so that I could understand them and decide whether and how to apply them. I relied most heavily on AI for software development. AI assistants played a central role in implementing, debugging and reviewing the code. I also used them to clarify technical concepts, draft code comments, prepare the figures, summaries and architecture diagrams.

I checked their output by comparing the implementations with the cited papers and reference code, by verifying that the reported numbers matched the tables produced by the summary scripts in results/, and by relying on runtime checks directly into the code.
