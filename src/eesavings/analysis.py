"""Calcola il costo degli exit e sceglie la threshold sui dati di calibration.
N conta le immagini, C le classi e K le threshold da provare."""

import os
from functools import cache

import numpy as np

from eesavings.data import NUM_CLASSES
from eesavings.fys import conf_measures, first_exit, ucb_lam
from eesavings.models import MultiExitResNet20, exit_costs

# 2 dataset × 4 regimi di training × 3 seed = 24 reti.
CIFAR_DIR = "outputs/cifar"
DATASETS = ["cifar10", "cifar100"]
REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
SEEDS = [0, 1, 2]

# EPS è il massimo risk ammesso. DELTA limita la probabilità di scegliere una regola che lo supera.
# Per la garanzia fisso rete, score, grid e ordine dei test prima della calibration. Le immagini di calibration devono
# essere indipendenti tra loro e seguire la distribuzione su cui userò la rete.
EPS, DELTA = 0.05, 0.1
# Lambda è la threshold comune alle head. Provo 201 valori da 1, dove tutti arrivano all'exit 9, fino a 0.
# I valori sono più vicini tra loro verso 1 per distinguere meglio gli score alti.
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])


def run_dir(dataset, regime, seed):
    """Restituisce il percorso del checkpoint e dei logits della rete identificata da dataset, regime e seed."""
    return os.path.join(CIFAR_DIR, dataset, regime, f"seed{seed}")


def all_runs():
    """Elenca le 24 combinazioni di dataset, regime di training e seed che identificano le reti."""
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


def load_logits(dataset, regime, seed, corruption=None, severity=None):
    """Carica i logits float32 (10000, 9, C) di una rete. Se ometto corruption legge il test clean,
    altrimenti prende la versione del test con la corruption e la severity richieste."""
    preds_dir = os.path.join(run_dir(dataset, regime, seed), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    # Le severity 1–5 corrispondono agli indici 0–4.
    path = os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy")
    return np.load(path, mmap_mode="r")[severity - 1]


@cache
def macs_of(dataset):
    """Restituisce i MAC spesi fino a ciascuno dei 9 exit e quelli della rete originale (plain).
    Il costo dipende dalla struttura della rete e dal numero di classi. Basta calcolarlo una volta per dataset."""
    costs, full_cost = exit_costs(MultiExitResNet20(NUM_CLASSES[dataset]))
    return np.asarray(costs, dtype=float), full_cost


def fractions_of(dataset):
    """Divide il costo di ogni exit per quello della rete plain. Restituisce le frazioni di risparmio per ciascun exit."""
    costs, full_cost = macs_of(dataset)
    return costs / full_cost


def consistency_losses(logits, confidences=None):
    """Simula tutte le threshold sui logits (N, 9, C), con score opzionali (N, 8).
    Restituisce 2 matrici (K, N), una per le consistency loss e una per gli exit scelti.
    Ogni riga è una threshold e ogni colonna è un'immagine."""
    # Uso la probabilità più alta di ogni head (max softmax) come score. Se non passo score, lo calcolo qui.
    if confidences is None:
        confidences = conf_measures(logits[:, :8])
    exits = np.stack([first_exit(confidences, threshold) for threshold in LAMBDAS])
    predictions = logits.argmax(axis=2)
    # Per ogni coppia (threshold, immagine) confronto la classe scelta con quella dell'exit 9. Se sono diverse
    # c'è disagreement e la loss vale 1, anche se entrambe le classi sono sbagliate. Non serve la label vera.
    chosen = predictions[np.arange(len(logits)), exits]
    # first_exit usa indici 0-based (0–8). Sommo 1 perché measure usa i numeri degli exit 1-based (1–9).
    return (chosen != predictions[:, -1]).astype(np.float32), exits + 1


def ucb_index(cal_losses):
    """Sceglie la threshold con UCB-WSR. In cal_losses (K, n_cal) ogni colonna è un'immagine di calibration.
    Restituisce l'indice i. Il valore della threshold è LAMBDAS[i]."""
    with np.errstate(divide="ignore"):
        return ucb_lam(cal_losses, EPS, DELTA)
