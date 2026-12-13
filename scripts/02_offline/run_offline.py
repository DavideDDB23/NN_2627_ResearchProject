"""Misura i savings su CIFAR-C se tengo la threshold clean, la ricalibro o adatto anche le head.
N conta le immagini, C le classi e K le threshold da provare. Lambda è la threshold comune agli exit."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, cast_features, head_weights
from eesavings.analysis import LAMBDAS, all_runs, consistency_losses, load_logits, macs_of, run_dir, ucb_index
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, load_cifar_c
from eesavings.models import MultiExitResNet20, default_device, predict
from eesavings.train import load_model

OUT_DIR = "outputs/offline"
# In ogni split uso immagini diverse per i 3 passaggi. Adatto le head su 4.000 immagini, scelgo la threshold
# su altre 3.000 (calibration) e misuro il risultato sulle ultime 3.000 (evaluation).
N_ADAPT, N_CAL = 4000, 3000
# Per le 2 regole che cambiano solo la threshold ho 5 split. Per le head adattate uso solo i primi 3 split.
N_SPLITS, N_ADAPT_SPLITS = 5, 3
COLUMNS = ["dataset", "regime", "seed", "method", "corruption", "severity", "split", "lambda", "risk", "savings",
           "E1", "E2", "E3", "acc9", "acc", "adaptation_forwards"]


def run_file(dataset, regime, seed):
    """Restituisce il percorso del CSV di una rete. I processi possono scrivere in parallelo su file diversi."""
    return os.path.join(OUT_DIR, "runs", f"{dataset}_{regime}_seed{seed}.csv")


def make_splits(n_trials, seed=0):
    """Prepara n_trials divisioni casuali del test. Per ciascuna restituisce 3 gruppi di indici senza sovrapposizioni.
    Lo stesso seed dà gli stessi gruppi per reti e corruption diverse. Posso confrontarle sulle stesse immagini."""
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        order = rng.permutation(N_TEST)
        splits.append((order[:N_ADAPT], order[N_ADAPT:N_ADAPT + N_CAL], order[N_ADAPT + N_CAL:]))
    return splits


def measure(losses, exits, correct, index, rows, fractions):
    """Valuta la threshold indicata da index sulle sole immagini in rows. Legge loss ed exit dalle matrici (K, N).
    Restituisce un dizionario con lambda, risk, savings, accuracy e i 3 tipi di disagreement E1, E2, E3."""
    # used conta gli exit da 1 a 9. Tolgo 1 per trovare la colonna in correct (N, 9) e il costo in fractions.
    used = exits[index, rows]
    # La media dei booleani usa float64. Evito che 150 disagreements su 3.000 risultino sopra il 5% per arrotondamento.
    disagree = losses[index, rows].astype(bool)
    right_used, right_exit9 = correct[rows, used - 1], correct[rows, -1]
    # In E1 sbaglia solo l'early exit, in E2 solo l'exit 9. In E3 sbagliano entrambi con classi diverse.
    # Tutti i disagreements contano per il risk. Per l'accuracy perdo una risposta in E1, ne guadagno una in E2 e in E3
    # non cambia nulla. Su tutte le immagini di evaluation valgono risk = E1 + E2 + E3 e acc9 − acc = E1 − E2.
    return {"lambda": float(LAMBDAS[index]), "risk": float(disagree.mean()),
            "savings": float(1.0 - fractions[used - 1].mean()),
            "E1": float((disagree & right_exit9).mean()), "E2": float((disagree & right_used).mean()),
            "E3": float((disagree & ~right_exit9 & ~right_used).mean()),
            "acc9": float(right_exit9.mean()), "acc": float(right_used.mean())}


def corruption_features(model, dataset, corruption, device):
    """Quando mancano le feature salvate, le ricalcola con la rete per una corruption.
    Restituisce un array (5, 10000, 4352) con una riga di feature per immagine e severity."""
    levels = []
    for images in load_cifar_c(dataset, corruption):
        _, features = predict(model, images, dataset, device, return_features=True)
        levels.append(cast_features(features))
    return np.stack(levels)


def analyse_run(run):
    """Prende una rete identificata da (dataset, regime, seed) e la valuta sul clean e su CIFAR-C.
    Salva un CSV con una riga per ogni combinazione provata di metodo, corruption, severity e split."""
    dataset, regime, seed = run
    torch.set_num_threads(1)
    network_dir = run_dir(dataset, regime, seed)
    preds_dir = os.path.join(network_dir, "preds")
    costs, full_cost = macs_of(dataset)
    fractions = costs / full_cost
    splits = make_splits(N_SPLITS)
    # La riga i di CIFAR-C corrisponde alla riga i del test clean. Posso usare le stesse label per l'analisi.
    labels = np.load(os.path.join(preds_dir, "test_labels.npy"))
    weights, biases = head_weights(network_dir)
    model, device = None, default_device()
    rows = []

    def record(method, corruption, severity, split_index, result):
        """Aggiunge una riga di risultati con i dati che identificano la rete, il metodo e lo split."""
        rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": method,
                     "corruption": corruption, "severity": severity, "split": split_index, **result})

    def correct_of(logits):
        """Dai logits (N, 9, C) ricava una tabella (N, 9). True indica che l'exit ha dato la classe corretta."""
        return logits.argmax(axis=2) == labels[:, None]

    # Per ogni split scelgo una threshold sui dati clean. Riutilizzandola su CIFAR-C misuro l'effetto
    # dello shift prima di cambiare l'exit rule.
    logits = load_logits(dataset, regime, seed)
    # losses ed exits hanno shape (K, N), una riga per threshold e una colonna per input.
    losses, exits = consistency_losses(logits)
    correct = correct_of(logits)
    clean_threshold_index = []
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        index = ucb_index(losses[:, cal_rows])
        clean_threshold_index.append(index)
        record("clean", "none", 0, split_index,
               measure(losses, exits, correct, index, eval_rows, fractions))

    for corruption in CORRUPTIONS:
        # Se mancano le feature salvate, carico la rete al primo bisogno e la riuso per le altre corruption.
        features_path = os.path.join(preds_dir, "cifar_c", f"{corruption}_features.npy")
        if os.path.exists(features_path):
            all_features = np.load(features_path, mmap_mode="r")
        else:
            if model is None:
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
                model = model.to(device)
            all_features = corruption_features(model, dataset, corruption, device)

        for severity in SEVERITIES:
            logits = load_logits(dataset, regime, seed, corruption, severity)
            # Le severity 1–5 hanno indici 0–4. A ogni livello si usano logits (10000, 9, C) e feature (10000, 4352).
            features = np.asarray(all_features[severity - 1])
            losses, exits = consistency_losses(logits)
            correct = correct_of(logits)
            # Cambio solo la threshold: confronto clean_threshold e recalibrated_threshold sulle stesse immagini.
            recalibrated_index = []
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                index = ucb_index(losses[:, cal_rows])
                recalibrated_index.append(index)
                record("clean_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, clean_threshold_index[split_index], eval_rows, fractions))
                record("recalibrated_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, index, eval_rows, fractions))
            # Prima adatto le head e scelgo L2. Solo dopo calibro la nuova rete su immagini diverse.
            # Se riusassi gli stessi dati, la regola che voglio calibrare dipenderebbe già dal sample di calibration.
            for split_index, (adapt_rows, cal_rows, eval_rows) in enumerate(splits[:N_ADAPT_SPLITS]):
                adapted_logits, fit_macs = adapt_heads(features, logits, adapt_rows[:N_FIT], adapt_rows[N_FIT:],
                                                       weights, biases)
                adapted_losses, adapted_exits = consistency_losses(adapted_logits)
                result = measure(adapted_losses, adapted_exits, correct_of(adapted_logits),
                                 ucb_index(adapted_losses[:, cal_rows]), eval_rows, fractions)
                # Mi serve l'exit 9 su tutte le 4.000 immagini di adaptation. Pago solo il tratto in più rispetto
                # a dove mi sarei fermato con la recalibrated threshold dello stesso split.
                to_exit9 = fractions[-1] - fractions[exits[recalibrated_index[split_index], adapt_rows] - 1]
                # Esprimo il costo iniziale in passaggi nella rete plain. Lo tengo separato dai savings sui nuovi
                # input per capire quando recupero la spesa.
                result["adaptation_forwards"] = fit_macs / full_cost + float(to_exit9.sum())
                record("head_adaptation", corruption, severity, split_index, result)

    path = run_file(dataset, regime, seed)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"done {dataset}/{regime}/seed{seed}", flush=True)


def main():
    """Esegue le valutazioni mancanti e unisce i 24 CSV in results/offline.csv.gz.
    Con --force ricalcola anche i risultati già presenti sul disco."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    pending = [run for run in all_runs() if args.force or not os.path.exists(run_file(*run))]
    if pending:
        with Pool(args.workers) as pool:
            # Assegno una rete per volta a ogni processo. Chi finisce prima può prendere la prossima rete
            # senza aspettare chi sta ancora ricalcolando le feature.
            pool.map(analyse_run, pending, chunksize=1)

    results = pd.concat([pd.read_csv(run_file(*run)) for run in all_runs()], ignore_index=True)
    os.makedirs("results", exist_ok=True)
    results[COLUMNS].to_csv("results/offline.csv.gz", index=False)


if __name__ == "__main__":
    main()
