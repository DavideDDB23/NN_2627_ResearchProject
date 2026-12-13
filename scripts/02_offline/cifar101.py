"""Controlla come cambiano i savings delle 12 reti CIFAR-10 sulle 2.000 nuove immagini di CIFAR-10.1 v6.
È lo shift naturale del progetto. Le immagini provengono da una raccolta diversa, senza corruption artificiali."""

import os

import numpy as np
import pandas as pd

from eesavings.analysis import REGIMES, SEEDS, fractions_of, load_logits, run_dir
from eesavings.fys import first_exit
from eesavings.models import MultiExitResNet20, predict
from eesavings.online import fit_vector_scaling, restart_lambda, tables, ucb_lambda
from eesavings.train import load_model

DATA_DIR = "data/cifar10.1"
OUT_DIR = "outputs/cifar101"
FRACTIONS = fractions_of("cifar10")


def export_logits():
    """Salva i logits (2000, 9, 10) di ciascuna rete su CIFAR-10.1. Usa la CPU e salta i file già presenti.
    Per questo confronto bastano le risposte degli exit, senza le label vere."""
    os.makedirs(OUT_DIR, exist_ok=True)
    images = None
    for regime in REGIMES:
        for seed in SEEDS:
            path = os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy")
            if os.path.exists(path):
                continue
            if images is None:
                images = np.load(os.path.join(DATA_DIR, "cifar10.1_v6_data.npy"), allow_pickle=False)
            model = load_model(MultiExitResNet20(10), os.path.join(run_dir("cifar10", regime, seed), "model.pt"))
            logits, _ = predict(model, images, "cifar10", "cpu")
            with open(path + ".tmp", "wb") as file:
                np.save(file, logits)
            os.replace(path + ".tmp", path)


def savings_and_risk(logits, threshold, scale=None, bias=None):
    """Prova una threshold sui logits delle immagini, con le eventuali correzioni di scala e bias.
    Restituisce i savings medi rispetto alla rete originale e la share di risposte diverse dall'exit 9 (risk)."""
    scores, predictions = tables(logits, scale, bias)
    # Gli indici vanno da 0 a 8. L'indice 8 indica l'exit 9, quindi il disagreement è sempre 0 per chi arriva lì.
    exits = first_exit(scores, threshold)
    disagree = predictions[np.arange(len(exits)), exits] != predictions[:, 8]
    return 1.0 - FRACTIONS[exits].mean(), float(disagree.mean())


def recalibrated_savings(half_a, half_b):
    """Usa i 2 fold dei dati, ciascuno con logits (1000, 9, 10). Calibra sul fold 1 e misura i savings
    sul fold 2, poi scambia i ruoli. Restituisce la media dei 2 risultati."""
    return np.mean([savings_and_risk(evaluation, ucb_lambda(calibration))[0]
                    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]])


def map_gain(half_a, half_b):
    """Misura quanto cambiano i savings aggiungendo le maps ai logits. Per ciascuno dei 2 fold calcola
    i savings con le maps meno quelli senza maps e restituisce la media delle 2 differenze."""
    gains = []
    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]:
        # In entrambi i metodi scelgo la threshold più conveniente entro il limite di risk EPS (epsilon).
        # È un confronto oracle perché scelgo e valuto la threshold sugli stessi dati. Ogni immagine pesa uguale.
        # Qui manca la garanzia che avrei calibrando con UCB-WSR su immagini separate.
        uniform = np.ones(len(evaluation))
        plain = savings_and_risk(evaluation, restart_lambda(evaluation, uniform, FRACTIONS, None, None))[0]
        # Per imparare scala e bias uso l'altra metà delle immagini, separata da quella di evaluation.
        scale, bias, _ = fit_vector_scaling(calibration)
        oracle_threshold = restart_lambda(evaluation, uniform, FRACTIONS, scale, bias)
        # Qui confronto i savings per immagine. Non sottraggo il costo iniziale per imparare le maps.
        gains.append(savings_and_risk(evaluation, oracle_threshold, scale, bias)[0] - plain)
    return np.mean(gains)


def main():
    """Confronta CIFAR-10 e CIFAR-10.1 per tutte le reti. Salva il risk a threshold fissa, i savings dopo
    la recalibration e il vantaggio delle maps in results/cifar101.csv."""
    export_logits()
    # Con un seed fisso tutte le reti vedono le stesse immagini nei 2 fold.
    order = np.random.default_rng(0).permutation(2000)
    half_a, half_b = order[:1000], order[1000:]
    # Per il risk a threshold fissa calibro su 5.000 immagini clean. Per confrontare i savings calibro invece
    # su 1.000 immagini per dataset perché il limite sul risk calcolato da WSR dipende da quante immagini uso.
    clean_order = np.random.default_rng(0).permutation(10000)
    calibration_rows, other_rows = clean_order[:5000], clean_order[5000:]
    results = []
    for regime in REGIMES:
        for seed in SEEDS:
            clean = load_logits("cifar10", regime, seed)
            shifted = np.load(os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy"))
            clean_threshold_risk = savings_and_risk(shifted, ucb_lambda(clean[calibration_rows]))[1]
            recalibrated_clean = recalibrated_savings(clean[calibration_rows[:1000]], clean[other_rows[:1000]])
            recalibrated_shifted = recalibrated_savings(shifted[half_a], shifted[half_b])
            maps_gain = map_gain(shifted[half_a], shifted[half_b])
            results.append({"regime": regime, "seed": seed, "clean_threshold_risk": clean_threshold_risk,
                            "recalibrated_clean": recalibrated_clean, "recalibrated_shifted": recalibrated_shifted,
                            "maps_gain": maps_gain})
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(results).to_csv("results/cifar101.csv", index=False)


if __name__ == "__main__":
    main()
