# Compute savings of early-exit networks under distribution shift

> How do the compute savings of an early-exit network with label-free risk control change when a distribution shift occurs, also considering an adaptation phase?

I measured compute savings on **24 nine-exit ResNet-20 models** trained on CIFAR-10 and CIFAR-100. All results are from my implementation unless I cite a published value.

At severity 3, I retain **59%** of clean MAC savings on CIFAR-10-C and **53%** on CIFAR-100-C after recalibration with max softmax and UCB-WSR. At the clean threshold, **65%** of the drop is already visible on CIFAR-10-C and **90%** on CIFAR-100-C. Four alternative exit rules retain **42–60%** and **43–54%** of their own clean savings.

At the same severity, I estimate that offline head adaptation needs about **86,000** additional inputs on CIFAR-10-C and **1.6 million** on CIFAR-100-C to repay its cost. Online, the difference in net savings between maps and the controller is uncertain over **30,000** shifted inputs.

## What I applied

- **Fast yet Safe** ([Jazbec et al. 2024](https://arxiv.org/abs/2405.20915)) controls disagreement with exit 9 offline. I set the risk limit ε to 5% and the failure probability bound δ to 10%.
- **UCB-WSR** gives me an upper bound on risk for each threshold λ.
- **Fixed-sequence testing** ([Angelopoulos et al. 2021](https://arxiv.org/pdf/2110.01052)) checks 201 thresholds from 1 down to 0. I stop at the first failed test and keep the last certified λ. If the first test fails, I use exit 9.
- **Self-distillation** trains the heads on labels and exit 9’s class probabilities.
- **Head adaptation** refits the linear layer of each intermediate head to exit 9’s class probabilities on 4,000 shifted images without labels.
- **Online audits** check random early predictions against exit 9 so I can update λ.
- **Vector scaling** learns a scale and bias per class and intermediate exit.

I calibrate and adapt without target labels. For each offline calibration I fix the model, score, grid and test order in advance. With i.i.d. calibration samples from the target distribution, the probability of choosing a threshold with true risk above ε is at most δ. This guarantee applies separately to each calibration. It does not carry over when I reuse the clean threshold after a shift.

## What I did

I trained 12 networks per dataset using three seeds for each of four regimes (joint, disjoint, mixed and joint with self-distillation). I tested 15 corruptions on CIFAR-10-C and CIFAR-100-C. I also tested natural shift on CIFAR-10.1.

- **Offline**, I compared five exit rules on the same saved logits and five splits at severities 3 and 5. The Pomponi variant also uses features that I recompute from the checkpoints. Each split reserves 4,000 images for adaptation, 3,000 for calibration and 3,000 for evaluation. I either kept the clean λ or recalibrated it for each corruption and severity. For max softmax I also adapted the heads before recalibration on three splits.
- **Online**, I compared a controller that updates λ with two variants. One learns logit maps after the shift by fitting a scale and a bias for each class at each head. The other uses a static cost-aware score learned on clean validation data.
- **Costs** include the backbone up to the chosen exit and every visited head. Offline inference savings exclude calibration and fitting. For offline payback and online net savings I also count the main operations of adaptation and the extra steps to exit 9 for adaptation or audits.

### Implementation checks

The scripts for these checks are not in this repository.

- My MAC counter matches a layer-by-layer calculation for the plain network and all nine exits.
- On all 10,000 test images, exit 9 of my disjoint models reaches 91.27% on CIFAR-10, close to the 91.25% in [He et al. 2016](https://arxiv.org/abs/1512.03385). On CIFAR-100 I get 65.90% after training on 45,000 images. [Tian et al. 2020](https://arxiv.org/abs/1910.10699) report 69.06% with [projection shortcuts](https://github.com/HobbitLong/RepDistiller/blob/master/models/resnet.py#L137-L144), a longer schedule and [all 50,000 training images](https://github.com/HobbitLong/RepDistiller/blob/master/dataset/cifar100.py#L60-L80).
- On the authors’ ImageNet logits for MSDNet, my code and [their code](https://github.com/metodj/RC-EENN/tree/3db9a52dfbbe8edb5d9b787b6f0712d4e580b9f4) select the same exits on their grid. I measured the reduction in mean exit index. My results are within 1.5 percentage points of the four MSDNet UCB entries for prediction consistency in [Jazbec et al. 2024, Table 2a and 2c](https://arxiv.org/pdf/2405.20915#page=23).

### Architecture

I simulate stopping at the first score above λ. My default score is the largest softmax probability. If no score exceeds λ, I use the original classifier at exit 9.

![Nine-exit ResNet-20 with the shapes and classifiers at each stage](docs/architecture/resnet20.svg)

![Residual block with the main path, identity shortcut and option A at stage transitions](docs/architecture/basic-block.svg)

## Key results

### Offline savings

I report the fraction of multiply-accumulate operations (MACs) saved against a plain ResNet-20. I divide mean recalibrated savings by mean clean savings to measure retention. I use max softmax and UCB-WSR unless stated otherwise.

| Offline at severity 3 | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Clean savings | 52.6% | 23.1% |
| Savings at fixed λ | 38.6% | 13.4% |
| Disagreement at fixed λ | 8.6% | 5.5% |
| Savings after recalibration | 31.1% | 12.3% |
| Disagreement after recalibration | 4.3% | 4.2% |
| Share of the savings drop already present at fixed λ | 65% | 90% |
| Clean savings retained | 59% | 53% |
| Harmful share, clean → fixed λ → recalibrated | 62% → 43% → 45% | 31% → 18% → 20% |
| Savings gained by head adaptation over recalibration | +4.5 points | +1.9 points |
| Extra inputs to repay head adaptation | ≈86,000 | ≈1.6 million |

To measure the share of the drop at fixed λ, I divide the drop from clean to fixed λ by the drop from clean to recalibrated λ. At fixed λ, mean disagreement exceeds 5% on both datasets. The 95% bootstrap intervals for retention go from 52% to 67% on CIFAR-10 and from 44% to 62% on CIFAR-100.

I split disagreements into three cases. Only the early exit is wrong in E1. Only exit 9 is wrong in E2. Both are wrong and predict different classes in E3. Risk is E1 + E2 + E3. The **harmful share** is mean E1 divided by mean risk. With max softmax it falls at fixed λ and rises slightly after recalibration. On CIFAR-10 E1 itself still grows at fixed λ, from 2.7% to 3.7% of inputs.

I measured head adaptation on three matched splits. At severity 3 it recovers 21% of the savings drop on CIFAR-10 and 18% on CIFAR-100. My notes set success at recovering a quarter of the drop in at least half of the cases. At severities 3 to 5 only 2 of 24 networks reach it. I estimate payback by dividing its mean extra cost, including the fits for five L2 values per head, by the mean gain per input over recalibration alone. This assumes the gain lasts.

On CIFAR-10.1 I retain 73% of clean savings. I calibrate on 1,000 images per fold here, so this share is not directly comparable with the table. With a threshold calibrated on 5,000 clean images, mean disagreement is 6.6%. Logit maps add no savings on average, even when I choose the threshold on the evaluation images.

### Alternative exit rules and bounds

I calibrated each rule separately on the same networks and splits with ε = 5% and δ = 10%. At severity 3, mean disagreement after recalibration with UCB-WSR ranges from 3.0% to 4.3% across rules and datasets. I report clean MAC savings and the fraction retained at that severity for each rule.

| Rule with UCB-WSR | CIFAR-10 clean | CIFAR-10 retained | CIFAR-100 clean | CIFAR-100 retained |
|---|---:|---:|---:|---:|
| Max softmax | 52.6% | 59.1% | 23.1% | 53.0% |
| Entropy | 52.0% | 59.5% | 22.2% | 53.1% |
| Agreement | 52.7% | 59.8% | 23.9% | 53.7% |
| Patience | 26.8% | 42.6% | 7.4% | 47.6% |
| Pomponi post-hoc | 22.5% | 41.9% | 2.2% | 42.8% |

I normalized the entropy criterion of [Teerapittayanon et al. 2016](https://arxiv.org/abs/1709.01686) and used one threshold across heads. For patience I counted consecutive predictions of the same class. My selected thresholds require 5–8 consecutive heads to agree. This corresponds to patience values of 4–7 in [Zhou et al. 2020](https://arxiv.org/abs/2006.04152).

For agreement I trained a logistic regression per head on clean validation data. I used the prediction history to estimate agreement with exit 9. The target follows [Schuster et al. 2021](https://arxiv.org/abs/2104.08803) and [Schuster et al. 2022](https://arxiv.org/abs/2207.07061).

I adapted the confidence loss of [Pomponi et al. 2022](https://doi.org/10.3390/e24010001). Their [branches](https://github.com/jaryP/ConfidenceBranchNetwok/blob/405d27388a0649ebd434e25c76997fe82f7d7bcb/utils.py#L293-L321) learn shared convolutional features for classification and confidence. With dropout enabled, their [training code](https://github.com/jaryP/ConfidenceBranchNetwok/blob/405d27388a0649ebd434e25c76997fe82f7d7bcb/base/trainer.py#L546-L568) blocks the classification gradient through the confidence weights.

I fitted one linear confidence layer per head on frozen features from labeled training data. I omitted sampling and dropout. Both the binary cross-entropy and the classification loss on weighted logits update these layers. I used the binary score with the same strict threshold at every head. These results apply only to my post-hoc variant.

At severity 3, all five rules save fewer MACs after recalibration than on clean data. Entropy and agreement retain at most 0.8 percentage points more than max softmax. With patience on CIFAR-10, only 44% of the drop is present at fixed λ.

Replacing UCB-WSR with the exact Clopper–Pearson bound changes clean savings by at most 1 percentage point across the five rules. Retention changes by less than 0.8 percentage points at both severities.

### Online savings

| Net savings vs. controller (percentage points) | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Static cost-aware score over the last 5,000 clean inputs | +0.64 | +2.02 |
| Maps over 30,000 shifted inputs, severity 3 | +0.03 | +0.23 |
| Maps over 30,000 shifted inputs, severity 5 | +1.70 | +1.20 |

I compared each variant with the controller on the same streams. For each dataset and severity I averaged ten repetitions per network and corruption pair (180 pairs). For maps, both 95% bootstrap intervals for the difference in net savings include zero at severity 3 and stay above zero at severity 5. The intervals at severity 3 do not establish equivalence. Over 30,000 shifted inputs the static score still saves 1.6 points more than the controller on CIFAR-100 at both severities. On CIFAR-10 both intervals include zero. On CIFAR-100 at severity 3 it also saves 1.35 points more than the maps.

Over all 30,000 shifted inputs at severity 3, mean disagreement is 5.5% for maps and 5.6% for the controller on CIFAR-10. It is 4.8% and 5.0% on CIFAR-100. In the last 10,000 inputs on CIFAR-100 the order reverses.

### CPU latency

I timed the plain network and all five rules on an Apple M5 CPU. Each rule stopped the forward pass at the selected exit. I used PyTorch 2.15 in eager mode, one intra-op thread and batch size 1.

For each dataset I fixed 100 random evaluation indices from split 0 across networks, methods and domains. I used the clean UCB-WSR threshold on clean data and recalibrated it for each corruption at severity 3.

I put clean and corrupted inputs in the same contiguous NCHW layout before warmup. I timed the forward pass from the prepared tensor, including the visited heads, scoring and exit decisions. After five warmup passes per method and domain I interleaved methods in a fixed order and kept the median of three timings per image. I compared mean times with the plain network on the same inputs. I computed MAC savings from the recorded exits.

| Max softmax | Time saved | MACs saved |
|---|---:|---:|
| CIFAR-10 clean | 30.0% | 52.3% |
| CIFAR-10 severity 3 | 1.1% | 29.7% |
| CIFAR-100 clean | −12.7% | 21.1% |
| CIFAR-100 severity 3 | −26.0% | 10.4% |

Negative time savings mean slower inference than the plain network. I measured a 1.1% time saving on CIFAR-10 at severity 3 in this run. I did not establish whether such a small gain is repeatable.

I checked all 192,000 exit choices across the five rules against the simulator. They matched. I pooled clean and shifted inputs on which max softmax reached exit 9. On those inputs the full path took 34.8% longer than plain inference on CIFAR-10 and 39.7% longer on CIFAR-100. I did not time individual components separately.

## Figures

- [Figure 1 · Offline savings](docs/figures/fig1_savings_by_method.png) separates the drop at fixed λ from the effect of recalibration. The purple curve adds the paired adaptation gain on three splits to the recalibrated mean on five.
- [Figure 2 · Disagreements](docs/figures/fig2_consistency_decomposition.png) shows when early exits hurt, help or leave both predictions wrong. Only this diagnosis and accuracy need test labels.
- [Figure 3 · Online stream](docs/figures/fig3_online_step_shift.png) shows net savings over time at severity 3, including the early costs of audits and fitting.

## What is new

I measured the fraction of clean MAC savings retained on CIFAR-C with label-free consistency control. I compared the clean threshold with a threshold recalibrated for each corruption and severity. I tracked the harmful share and estimated how many additional inputs repay head adaptation. **I did not find this combination in the work I reviewed in December 2026.**

- **Shift.** [Mehra et al. 2022](https://arxiv.org/abs/2212.01562) study multi-exit networks under corruptions without risk control. [Khazem 2026](https://arxiv.org/abs/2602.03043) calibrates exits with conformal risk control and labels, then reports corruption error but no savings on CIFAR-10-C at severity 3. [Dong et al. 2026, Section 5.6](https://arxiv.org/html/2606.30852v3#S5.SS6) compare unchanged and recalibrated policies when reasoning models change task, with labels and token costs. [Sanjalawe et al. 2026](https://doi.org/10.3390/a19121059) use labeled source calibration data and an unlabeled target window to recalibrate a gate for prediction errors. On image captioning, [Bajpai and Hanawal 2025, Table 5](https://arxiv.org/html/2509.23666v1#S5.T5) report that the speedup of Fast yet Safe, listed as EERS, grows from 1.47× to 1.68× with Gaussian noise. For that corruption my savings at fixed λ also grow from severity 2 to 5 but stay below clean savings.
- **Disagreements.** With exit 9 as the reference, E1 and E2 correspond to the negative and positive flips of [Yan et al. 2021](https://arxiv.org/abs/2011.09161). [Balachandran 2026](https://arxiv.org/pdf/2609.17560v2#page=5) describes all three cases conditional on disagreement. [Dong et al. 2026](https://arxiv.org/pdf/2606.30852v3#page=7) give the accuracy gap identity. Exit 9 accuracy minus early exit accuracy equals E1 − E2. An [anonymous ICLR 2027 submission](https://openreview.net/forum?id=wbXdPogQnU) tests random audits under shift. Its Table 47 reports disagreement, corrections and harms for a cascade on corrupted Imagenette at a fixed threshold.
- **Adaptation and payback.** [Jia et al. 2024](https://doi.org/10.52202/079017-1371) adapt early-exit ensembles at test time without labels on CIFAR-10-C and CIFAR-100-C. [Bajpai and Hanawal 2024](https://arxiv.org/abs/2410.04424) adapt early-exit language models to a new domain without target labels. [Dong et al. 2026, Table 7](https://arxiv.org/pdf/2606.30852v3#page=19) estimate how many requests repay training data collection in tokens. I measure the extra MACs of adapting intermediate heads relative to recalibration alone.
- **Online control and latency.** [Dai et al. 2024](https://arxiv.org/abs/2312.05385) use full model feedback to update thresholds. [Yu et al. 2026](https://arxiv.org/abs/2601.22446) replace the early answer on random checks and use inverse propensity weighting to control weighted cumulative risk. [Dehghani et al. 2022](https://arxiv.org/abs/2110.12894) explain why operation counts can be poor predictors of runtime.

## Limits

- I tested one architecture, synthetic shifts and one small natural shift. I found no published numbers under the same protocol for retained savings, the drop at fixed λ, harmful share or adaptation payback.
- My averages mix four training regimes. Joint with self-distillation saves 58.4% and 29.4% of clean MACs, but its exit 9 reaches 87.40% and 62.05% accuracy. Disjoint saves 38.2% and 15.2% with 91.27% and 65.90%. I measured these accuracies on all 10,000 test images. My ε limits disagreement with exit 9 of the same model, so it does not bound the accuracy lost against a plain network.
- I compared exit rules and bounds within my implementation. For head adaptation my baseline was recalibration alone. Online I compared variants of my own controller. I did not benchmark other published adaptation or online methods.
- The MAC estimates exclude scoring operations outside the heads, map inference, holdout checks and optimizer overhead. Every visited head computes its confidence layer, even when the rule ignores it.
- Latency is specific to one machine, runtime, split and sample. Published timings use different setups.
- Both exits can agree on a wrong answer. My controller tracks ε without an online certificate. At severity 3, mean disagreement over all 30,000 shifted inputs exceeds ε in 86% of pairs on CIFAR-10 and 51% on CIFAR-100 for the controller. For maps the shares are 84% and 29%.
- The maps know when the shift starts. During data collection they audit 25% of early exits in expectation, compared with 5% for the controller. I cannot isolate the contribution of the maps from these differences. I did not vary the online hyperparameters.
- I sampled online inputs with replacement. The last window is separate from fitting if fitting ends before the pool switch at step 25,000.

## Reproduce

Run from the repository root. All summaries use the saved tables in `results/`.

```bash
conda create -n eesavings python=3.11
conda activate eesavings
pip install -e .
python scripts/02_offline/summarize_offline.py
python scripts/03_online/summarize_online.py
```

To check the alternative rules and CPU timings without rerunning the experiments, use the same environment.

```bash
PYTHONPATH=scripts/02_offline python - <<'PY'
import pandas as pd
import alternative_rules
import measure_latency

alternative_rules.summarize(pd.read_csv("results/alternative_rules.csv.gz"))
measure_latency.summarize(pd.read_csv("results/latency.csv.gz"))
PY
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
python scripts/02_offline/alternative_rules.py
python scripts/02_offline/measure_latency.py
# 3. Online
python scripts/03_online/run_online.py
# 4. Figures
python scripts/04_figures/make_figures.py
```

I run `alternative_rules.py` first. It saves the calibrated thresholds in `results/alternative_rules.csv.gz` and the confidence weights under `outputs/verifiche_dicembre/alternative_rules/pomponi/`. Then `measure_latency.py` reads both and writes `results/latency.csv.gz`.

A full run overwrites the tables and plots. GPU nondeterminism, device differences and changes in batch order can affect retraining.

## Layout

- `src/eesavings/` holds the models and methods.
- `scripts/` runs steps 01–04 and the summaries.
- `results/` holds six tables.
- `docs/` holds plots, diagrams and my [handwritten development notes](docs/appunti_sviluppo/Appunti_a_mano.pdf).
- `data/` and `outputs/` hold local datasets, checkpoints and predictions.

## Implementation sources

I adapted the [residual block and He initialization by Idelbayev](https://github.com/akamaster/pytorch_resnet_cifar10) and used layer names from [Pomponi et al. 2022](https://github.com/jaryP/ConfidenceBranchNetwok) and heads inspired by [Kaya et al. 2019](https://proceedings.mlr.press/v97/kaya19a.html). I reused the softmax and UCB-WSR functions from the [Fast yet Safe code](https://github.com/metodj/RC-EENN) in my [risk control code](src/eesavings/fys.py).

I used joint, disjoint and mixed training from [Kubaty et al. 2025](https://proceedings.mlr.press/v267/kubaty25a.html). My self-distillation variant draws on [Zhang et al. 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhang_Be_Your_Own_Teacher_Improve_the_Performance_of_Convolutional_Neural_ICCV_2019_paper.pdf) and [Phuong and Lampert 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Phuong_Distillation-Based_Training_for_Multi-Exit_Architectures_ICCV_2019_paper.pdf).

My controller draws on selective verification by [Kiyani et al. 2026](https://arxiv.org/abs/2602.17633) and inverse-probability weighting by [Gibbs et al. 2026](https://arxiv.org/abs/2610.31662). I fitted vector scaling from [Guo et al. 2017](https://proceedings.mlr.press/v70/guo17a.html) to the probabilities from exit 9.

## My contribution and use of AI

I was responsible for the scientific reasoning behind this project. I formulated the research question, chose the methods and designed the experiments. I decided how to evaluate the results, interpreted them and drew the conclusions.

Throughout every stage of the project, I worked with AI assistants to brainstorm and evaluate candidate methods or implementations that I did not know. I asked them to explain those methods so that I could understand them and decide whether and how to apply them. I relied most heavily on AI for software development. AI assistants played a central role in implementing, debugging and reviewing the code. I also used them to clarify technical concepts, draft code comments, prepare the figures, summaries and architecture diagrams. In December they also searched for related work, proposed comparisons and drafted parts of this README.

I checked their output against the cited papers and reference code. For the MACs, the accuracy and the selected exits I used the independent comparisons listed under [Implementation checks](#implementation-checks). I compared the reported results with the tables in `results/` and the timed exits with the simulator. The assistants ran most of these checks and I reviewed the results.
