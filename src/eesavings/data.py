"""Prepara le immagini CIFAR per la rete. N è il numero di immagini e B il batch size."""

import os

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
CIFAR = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
CIFAR_C_FOLDER = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}

# Anche dopo lo shift uso mean e std del training set, cioè media e deviazione standard per channel.
# Se le ricalcolassi sul test set, la normalization si adatterebbe già allo shift.
MEAN = {"cifar10": (0.4914, 0.4822, 0.4465), "cifar100": (0.5071, 0.4865, 0.4409)}
STD = {"cifar10": (0.2470, 0.2435, 0.2616), "cifar100": (0.2673, 0.2564, 0.2762)}

N_TRAIN_FULL = 50000
N_VAL = 5000
N_TEST = 10000

# CIFAR-C applica 15 tipi di corruption alle immagini clean. La severity indica l'intensità, da 1 a 5.
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]


def train_val_indices():
    """Divide gli indici delle immagini in train (45000,) e validation (5000,).
    Con lo stesso seed tutte le reti si allenano e si confrontano sulle stesse immagini."""
    order = np.random.default_rng(0).permutation(N_TRAIN_FULL)
    return np.sort(order[N_VAL:]), np.sort(order[:N_VAL])


def cifar_datasets(dataset):
    """Restituisce 2 split di CIFAR senza immagini in comune, 45.000 per il training e 5.000 per la validation."""
    root = os.path.join("data", dataset)
    normalize = transforms.Normalize(MEAN[dataset], STD[dataset])
    # Uso la data augmentation solo nel training. RandomCrop cambia il ritaglio e RandomHorizontalFlip può ribaltarlo.
    # In validation l'immagine resta sempre la stessa. La shape finale è (3, 32, 32) in entrambi gli split.
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    # Creo 2 copie del dataset perché Torchvision applica la stessa transform a tutte le immagini di ogni copia.
    train = CIFAR[dataset](root, train=True, transform=train_transform, download=True)
    val = CIFAR[dataset](root, train=True, transform=eval_transform, download=True)
    train_indices, val_indices = train_val_indices()
    return Subset(train, train_indices), Subset(val, val_indices)


def cifar_arrays(dataset):
    """Carica le immagini originali di validation e test come array uint8 (N, 32, 32, 3).
    Restituisce anche le label del test (10000,) per misurare l'accuracy."""
    root = os.path.join("data", dataset)
    train = CIFAR[dataset](root, train=True, download=True)
    test = CIFAR[dataset](root, train=False, download=True)
    _, val_indices = train_val_indices()
    return train.data[val_indices], test.data, np.array(test.targets)


def load_cifar_c(dataset, corruption):
    """Carica una corruption di CIFAR-C. Restituisce le immagini (5, N, 32, 32, 3) dalla severity 1 alla 5."""
    path = os.path.join("data", CIFAR_C_FOLDER[dataset], f"{corruption}.npy")
    # La riga i è la stessa immagine del test clean a tutte le severity. Posso quindi usare la stessa label.
    images = np.load(path, mmap_mode="r")
    return images.reshape(len(SEVERITIES), N_TEST, 32, 32, 3)


def to_tensor_batch(images, dataset):
    """Normalizza un batch di immagini uint8 (B, 32, 32, 3) e restituisce un tensor float32 (B, 3, 32, 32)."""
    # Qui le immagini CIFAR sono (B, height, width, channels). Conv2d si aspetta (B, channels, height, width).
    # Divido per 255 per portare i pixel da [0, 255] a [0, 1], come fa ToTensor nel train.
    pixels = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
    # Con la shape (1, 3, 1, 1) il broadcasting applica la stessa mean e la stessa std a tutti i pixel di ogni channel.
    mean = torch.tensor(MEAN[dataset]).view(1, 3, 1, 1)
    std = torch.tensor(STD[dataset]).view(1, 3, 1, 1)
    return (pixels - mean) / std
