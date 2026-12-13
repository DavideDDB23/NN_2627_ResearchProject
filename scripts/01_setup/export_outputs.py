"""Salva le risposte dei 9 exit per poter provare regole diverse senza rieseguire la rete.
N è il numero di immagini e C il numero di classi."""

import argparse
import os

import numpy as np

from eesavings.adaptation import cast_features
from eesavings.analysis import all_runs, run_dir
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model


def export_network(network_dir, dataset, device, save_features):
    """Carica una rete da model.pt e salva in preds i logits (N, 9, C) di validation, test clean e CIFAR-C.
    Per CIFAR-C salva anche le feature (N, 4352) di ogni severity se save_features è True."""
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
    model = model.to(device)
    out = os.path.join(network_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)

    # Uso la validation per imparare lo score cost-aware. Le label di test servono a misurare l'accuracy
    # e a distinguere gli error types (E1, E2, E3). La scelta della threshold non richiede queste label.
    val, test, labels = cifar_arrays(dataset)
    for split, images in [("val", val), ("test", test)]:
        logits, _ = predict(model, images, dataset, device)
        np.save(os.path.join(out, f"{split}_logits.npy"), logits)

    for corruption in CORRUPTIONS:
        # predict si aspetta una lista di immagini. Unisco le 5 severity in un array (50000, 32, 32, 3).
        # Quando salvo separo di nuovo le severity, così i logits hanno shape (5, 10000, 9, C).
        images = load_cifar_c(dataset, corruption)
        logits, features = predict(model, images.reshape(-1, 32, 32, 3), dataset, device, return_features=save_features)
        shape = (len(SEVERITIES), N_TEST)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits.reshape(*shape, N_EXITS, -1))
        if save_features:
            levels = features.reshape(*shape, -1)
            features = np.stack([cast_features(level) for level in levels])
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"), features)

    # Al riavvio lo script salta la rete se trova questo file, quindi lo scriviamo per ultimo.
    np.save(os.path.join(out, "test_labels.npy"), labels)
    print("saved in", out, flush=True)


def main():
    """Scorre le 24 reti ed esporta solo quelle già allenate per cui manca test_labels.npy.
    La presenza di quel file indica che il salvataggio è arrivato alla fine."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    for dataset, regime, seed in all_runs():
        network_dir = run_dir(dataset, regime, seed)
        if not os.path.exists(os.path.join(network_dir, "model.pt")):
            continue
        if os.path.exists(os.path.join(network_dir, "preds", "test_labels.npy")):
            continue
        # Salvo le feature solo per il seed 0 per occupare meno spazio. Per gli altri seed le ricalcolo quando servono.
        export_network(network_dir, dataset, args.device, save_features=seed == 0)


if __name__ == "__main__":
    main()
