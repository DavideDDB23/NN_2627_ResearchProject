"""Confronta 5 exit rule con UCB-WSR e Clopper–Pearson sugli stessi split di run_offline.py.
Per ogni rete misura i savings sul clean e a severity 3 e 5 con la threshold clean e quella ricalibrata.
N conta le immagini, C le classi e K le threshold da provare."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import beta

from eesavings.adaptation import MAX_ITER, split_by_exit
from eesavings.analysis import (DELTA, EPS, REGIMES, SEEDS, all_runs, consistency_losses, fractions_of,
                                load_logits, run_dir, ucb_index)
from eesavings.data import CIFAR, CORRUPTIONS, NUM_CLASSES, cifar_arrays, load_cifar_c, train_val_indices
from eesavings.fys import conf_measures, softmax
from eesavings.models import MultiExitResNet20, default_device, predict
from eesavings.scores import cost_aware_scores, fit_cost_aware
from eesavings.train import load_model
from run_offline import N_SPLITS, make_splits, measure
from summarize_offline import hierarchical_bootstrap

OUT_DIR = "outputs/verifiche_dicembre/alternative_rules"
RULES = ["max_softmax", "entropy", "patience", "agreement", "pomponi"]
SEVERITIES = [3, 5]
# Con costo 0 per le head e 1 per l'exit 9 il moltiplicatore vale 1. Uso solo la probabilità di agreement.
NO_COST = np.array([0.0] * 8 + [1.0])
# Pomponi et al. 2022 pesano la BCE sulle confidence con beta = 1 (configurazione bernulli_logits del loro codice).
BETA = 1.0
COLUMNS = ["dataset", "regime", "seed", "rule", "bound", "method", "corruption", "severity", "split", "lambda",
           "risk", "savings", "E1", "E2", "E3", "acc9", "acc"]


def run_file(dataset, regime, seed):
    """Restituisce il percorso del CSV di una rete."""
    return os.path.join(OUT_DIR, "runs", f"{dataset}_{regime}_seed{seed}.csv")


def train_arrays(dataset):
    """Carica le 45.000 immagini di training (N, 32, 32, 3) con le label (N,). Servono solo a Pomponi."""
    train = CIFAR[dataset](os.path.join("data", dataset), train=True, download=True)
    indices, _ = train_val_indices()
    return train.data[indices], np.array(train.targets)[indices]


def features_of(model, images, dataset, device):
    """Esegue la rete sulle immagini (N, 32, 32, 3) e restituisce le feature (N, 4352) delle 8 head."""
    return predict(model, images, dataset, device, return_features=True)[1]


def entropy_scores(logits):
    """Adatta il criterio di BranchyNet a una threshold comune. Dai logits (N, 9, C) ricava gli score (N, 8).
    Uso 1 meno l'entropy normalizzata, così lo score cresce quando la predizione è più sicura."""
    probabilities = softmax(logits[:, :8], axis=2)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=2)
    # clip evita score appena sopra 1 per arrotondamento. Con lambda = 1 nessuna head deve uscire.
    return np.clip(1.0 - entropy / np.log(logits.shape[2]), 0.0, 1.0)


def patience_scores(logits):
    """Dai logits (N, 9, C) ricava gli score (N, 8). Per (k − 1)/8 ≤ lambda < k/8 servono k head concordi di fila.
    PABEE conta k − 1 transizioni. Sotto 1/8 esco alla prima head, mentre il loro codice con patience 0 usa
    tutta la rete. Con lambda = 1 arrivo sempre all'exit 9."""
    predictions = logits[:, :8].argmax(axis=2)
    run = np.ones(predictions.shape)
    for exit_index in range(1, 8):
        same = predictions[:, exit_index] == predictions[:, exit_index - 1]
        run[:, exit_index] = np.where(same, run[:, exit_index - 1] + 1, 1)
    return run / 8


def fit_pomponi(features, logits, labels):
    """Allena solo gli 8 layer confidence con la loss di Pomponi et al. 2022 adattata al fit post-hoc.
    Uso feature (N, 4352), logits (N, 9, C) e label (N,) del training clean, senza RelaxedBernoulli né dropout.
    Il fit con LBFGS full-batch restituisce 8 vettori di pesi (D,) e i bias (8,)."""
    blocks = [torch.from_numpy(block) for block in split_by_exit(features)]
    head_logits = torch.from_numpy(logits[:, :8])
    targets = torch.from_numpy(labels)
    n = len(targets)
    # Il target della BCE vale 1 se la head dà la classe corretta. Per ogni head bilancio le predizioni
    # corrette e sbagliate, come prior_mode "ones" nel loro trainer.
    correct = (head_logits.argmax(dim=2) == targets[:, None]).float()
    n_correct = correct.sum(dim=0)
    balance = torch.where(correct.bool(), n / (2 * n_correct), n / (2 * (n - n_correct)))
    weights = [torch.zeros(block.shape[1], requires_grad=True) for block in blocks]
    biases = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.LBFGS(weights + [biases], max_iter=MAX_ITER, line_search_fn="strong_wolfe")

    def closure():
        """Calcola la cross-entropy della somma pesata dei logits più la BCE sulle confidence e i gradienti."""
        optimizer.zero_grad()
        confidence = torch.sigmoid(torch.stack([block @ weight for block, weight in zip(blocks, weights)], 1) + biases)
        # Il peso della head è la sua confidence moltiplicata per la probabilità di raggiungerla (normalize_weights).
        reach = torch.cumprod(torch.cat([torch.ones(n, 1), 1 - confidence[:, :-1]], dim=1), dim=1)
        mixed = ((confidence * reach)[:, :, None] * head_logits).sum(dim=1)
        bce = F.binary_cross_entropy(confidence.clamp(1e-4, 1 - 1e-4), correct, weight=balance)
        # Senza la maschera di dropout in no_grad anche la cross-entropy aggiorna le confidence.
        # Ometto la cross-entropy separata dell'exit 9 perché il suo classifier è frozen.
        loss = F.cross_entropy(mixed, targets) + BETA * bce
        loss.backward()
        return loss

    optimizer.step(closure)
    return [weight.detach().numpy() for weight in weights], biases.detach().numpy()


def pomponi_scores(features, weights, biases):
    """Dalle feature (N, 4352) calcola lo score binary non cumulativo (N, 8) di Pomponi et al.
    Uso score > lambda per tutte le head. Gli autori usano ≥ e nel loro script impongono almeno 0,7 alla prima."""
    z = np.stack([block @ weight for block, weight in zip(split_by_exit(features), weights)], axis=1) + biases
    return 1.0 / (1.0 + np.exp(-z))


def cp_index(cal_losses):
    """Come ucb_index, ma con l'upper bound esatto di Clopper–Pearson per loss 0/1. In cal_losses (K, n_cal)
    ogni riga è una threshold. Tengo l'ultima threshold prima del primo bound ≥ EPS e restituisco il suo indice."""
    n = cal_losses.shape[1]
    k = cal_losses.sum(axis=1)
    # Con k disagreement su n immagini uso il quantile 1 − DELTA della Beta(k + 1, n − k).
    # Se k = n il bound vale 1. maximum evita di passare 0 come secondo parametro della Beta.
    upper = np.where(k < n, beta.ppf(1 - DELTA, k + 1, np.maximum(n - k, 1)), 1.0)
    failed = np.flatnonzero(upper >= EPS)
    if len(failed) == 0:
        return len(upper) - 1
    return max(failed[0] - 1, 0)


def analyse_run(run):
    """Valuta le 5 exit rule con i 2 bound su una rete, sul clean e su CIFAR-C a severity 3 e 5. Salva un CSV."""
    dataset, regime, seed = run
    torch.set_num_threads(1)
    network_dir = run_dir(dataset, regime, seed)
    preds_dir = os.path.join(network_dir, "preds")
    fractions = fractions_of(dataset)
    splits = make_splits(N_SPLITS)
    labels = np.load(os.path.join(preds_dir, "test_labels.npy"))
    device = default_device()
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt")).to(device)

    # Per l'agreement uso la validation clean e per Pomponi il training clean con le label.
    # Le label di test servono solo per l'accuracy e la scomposizione del risk. Scelgo lambda senza usarle.
    agreement = fit_cost_aware(np.load(os.path.join(preds_dir, "val_logits.npy")))
    train_images, train_labels = train_arrays(dataset)
    train_logits, train_features = predict(model, train_images, dataset, device, return_features=True)
    pomponi = fit_pomponi(train_features, train_logits, train_labels)
    del train_features
    # Salvo le confidence allenate per riusarle nella misura di latenza.
    os.makedirs(os.path.join(OUT_DIR, "pomponi"), exist_ok=True)
    np.savez(os.path.join(OUT_DIR, "pomponi", f"{dataset}_{regime}_seed{seed}.npz"),
             weights=np.concatenate(pomponi[0]), biases=pomponi[1])

    def scores_of(rule, logits, features):
        """Restituisce gli score (N, 8) della regola. Esco alla prima head con score sopra lambda."""
        if rule == "max_softmax":
            return conf_measures(logits[:, :8])
        if rule == "entropy":
            return entropy_scores(logits)
        if rule == "patience":
            return patience_scores(logits)
        if rule == "agreement":
            return cost_aware_scores(agreement, logits, NO_COST)
        return pomponi_scores(features, *pomponi)

    rows, clean_index = [], {}

    def evaluate(corruption, severity, logits, features):
        """Calibra e misura tutte le regole su un dominio. Sul clean salva le threshold per clean_threshold."""
        correct = logits.argmax(axis=2) == labels[:, None]
        for rule in RULES:
            losses, exits = consistency_losses(logits, scores_of(rule, logits, features))
            for bound, choose in (("wsr", ucb_index), ("cp", cp_index)):
                for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                    index = choose(losses[:, cal_rows])
                    key = {"dataset": dataset, "regime": regime, "seed": seed, "rule": rule, "bound": bound,
                           "corruption": corruption, "severity": severity, "split": split_index}
                    if severity == 0:
                        clean_index[rule, bound, split_index] = index
                        methods = [("clean", index)]
                    else:
                        methods = [("clean_threshold", clean_index[rule, bound, split_index]),
                                   ("recalibrated_threshold", index)]
                    for method, chosen in methods:
                        result = measure(losses, exits, correct, chosen, eval_rows, fractions)
                        rows.append({**key, "method": method, **result})

    _, test_images, _ = cifar_arrays(dataset)
    evaluate("none", 0, load_logits(dataset, regime, seed), features_of(model, test_images, dataset, device))
    for corruption in CORRUPTIONS:
        images = load_cifar_c(dataset, corruption)
        for severity in SEVERITIES:
            # Le feature di CIFAR-C sono salvate solo per 8 reti. Le ricalcolo sempre, così tutte le reti seguono
            # la stessa strada. I logits restano quelli salvati, gli stessi di run_offline.py.
            features = features_of(model, images[severity - 1], dataset, device)
            logits = np.asarray(load_logits(dataset, regime, seed, corruption, severity))
            evaluate(corruption, severity, logits, features)

    path = run_file(dataset, regime, seed)
    pd.DataFrame(rows)[COLUMNS].to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"done {dataset}/{regime}/seed{seed}", flush=True)


def summarize(results):
    """Per dataset, regola, bound e severity stampa i savings clean, a lambda fissa e ricalibrata, la share trattenuta
    con il bootstrap interval al 95%, la quota del calo già a lambda fissa, il risk e la harmful share E1/risk."""
    lines = []
    for (dataset, rule, bound), group in results.groupby(["dataset", "rule", "bound"], sort=False):
        clean = group[group.method == "clean"]
        clean_cube = clean.set_index(["regime", "seed", "split"]).savings.unstack("split").sort_index()
        clean_cube = clean_cube.to_numpy().reshape(len(REGIMES), len(SEEDS), N_SPLITS)
        for severity in SEVERITIES:
            fixed = group[(group.severity == severity) & (group.method == "clean_threshold")]
            recalibrated = group[(group.severity == severity) & (group.method == "recalibrated_threshold")]
            cube = recalibrated.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split")
            cube = cube.sort_index().to_numpy().reshape(len(REGIMES), len(SEEDS), len(CORRUPTIONS), N_SPLITS)
            low, high = hierarchical_bootstrap(cube, clean_cube, np.random.default_rng(0))
            s_clean, s_fixed, s_recalibrated = clean.savings.mean(), fixed.savings.mean(), recalibrated.savings.mean()
            lines.append({"dataset": dataset, "rule": rule, "bound": bound, "severity": severity,
                          "clean": s_clean, "fixed": s_fixed, "recalibrated": s_recalibrated,
                          "retained": s_recalibrated / s_clean, "low": low, "high": high,
                          # Quota del calo clean → ricalibrata che c'è già con la threshold clean.
                          "drop_at_fixed": (s_clean - s_fixed) / (s_clean - s_recalibrated),
                          "risk_clean": clean.risk.mean(), "risk_fixed": fixed.risk.mean(),
                          "risk_recalibrated": recalibrated.risk.mean(),
                          "E1_share_clean": clean.E1.mean() / clean.risk.mean(),
                          "E1_share_fixed": fixed.E1.mean() / fixed.risk.mean(),
                          "E1_share_recalibrated": recalibrated.E1.mean() / recalibrated.risk.mean()})
    print(pd.DataFrame(lines).round(3).to_string(index=False))


def main():
    """Valuta le reti mancanti, unisce i 24 CSV in results/alternative_rules.csv.gz e stampa il riepilogo."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    pending = [run for run in all_runs() if not os.path.exists(run_file(*run))]
    if pending:
        with Pool(args.workers) as pool:
            pool.map(analyse_run, pending, chunksize=1)

    results = pd.concat([pd.read_csv(run_file(*run)) for run in all_runs()], ignore_index=True)
    results.to_csv("results/alternative_rules.csv.gz", index=False)
    summarize(results)


if __name__ == "__main__":
    main()
