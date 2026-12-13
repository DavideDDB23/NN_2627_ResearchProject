"""Allena e salva 24 reti, una per ogni combinazione di 2 dataset, 4 metodi di training e 3 seed."""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from eesavings.analysis import DATASETS, REGIMES, SEEDS, run_dir
from eesavings.data import NUM_CLASSES, cifar_datasets
from eesavings.models import MultiExitResNet20, default_device
from eesavings.train import train_regime

# Tutti i metodi hanno 320 epochs in totale. disjoint e mixed le dividono in 2 fasi da 160.
EPOCHS = 160
BATCH_SIZE = 128


def train_one(dataset, regime, seed, device, workers):
    """Prepara i batch di train e validation, allena una rete e salva i pesi in model.pt.
    Dataset, regime e seed identificano la rete. device e workers decidono dove allenarla e come caricare i dati."""
    train_set, val_set = cifar_datasets(dataset)
    # Fisso il seed prima di creare la rete perché i pesi iniziali sono casuali.
    torch.manual_seed(seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    # Il loader mescola le immagini e assegna i seed ai worker, i processi che preparano i batch a ogni epoch.
    # train_phase reimposta il generatore a ogni fase. Con lo stesso numero di worker ritrovo lo stesso ordine
    # dei batch e le stesse trasformazioni casuali.
    generator = torch.Generator().manual_seed(seed)
    loader_args = dict(num_workers=workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, batch_size=500, shuffle=False, **loader_args)

    def make_model():
        """Crea una ResNet-20 con 9 exit. Ognuno produce 10 o 100 logits per immagine a seconda del dataset."""
        return MultiExitResNet20(NUM_CLASSES[dataset])

    # Con lo stesso dataset e seed, disjoint e mixed riusano il backbone salvato dopo la fase 1.
    backbone_dir = run_dir(dataset, "backbone", seed)
    train_regime(make_model, regime, train_loader, val_loader, EPOCHS, device, run_dir(dataset, regime, seed),
                 backbone_dir, seed=seed)


def main():
    """Avvia il training delle reti che non hanno ancora model.pt. Se una fase si interrompe,
    al riavvio riparte dall'inizio di quella fase."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for dataset in DATASETS:
        for seed in SEEDS:
            for regime in REGIMES:
                if not os.path.exists(os.path.join(run_dir(dataset, regime, seed), "model.pt")):
                    train_one(dataset, regime, seed, args.device, args.workers)
                    print("trained", dataset, regime, seed, flush=True)


if __name__ == "__main__":
    main()
