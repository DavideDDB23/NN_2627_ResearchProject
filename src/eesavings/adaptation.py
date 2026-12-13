"""Adatta le 8 head dopo lo shift senza usare le label vere. Aggiorna solo i layer Linear che producono i logits.
N conta le immagini, C le classi e D le feature di una singola head."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
# Uso 3.000 immagini per adattare i pesi (fit) e ne tengo da parte 1.000 (holdout) per scegliere L2.
# Un valore di L2 più alto spinge i pesi a restare più vicini a quelli originali.
N_FIT = 3000
MAX_ITER = 100


def cast_features(features):
    """Prova a salvare le feature (N, 4352) con meno memoria. Restituisce una copia in float16 se tutti i valori
    rientrano nei suoi limiti, altrimenti restituisce l'array originale."""
    limit = np.finfo(np.float16).max
    if features.min() < -limit or features.max() > limit:
        return features
    return features.astype(np.float16)


def split_by_exit(features):
    """Separa le 4352 colonne delle feature (N, 4352) per ritrovare quelle di ogni head.
    Restituisce 8 array float32 (N, D), con D pari a 256, 512 o 1024 a seconda della head."""
    # La head 1 usa le prime 256 colonne, la head 2 le 256 successive e così via.
    # L'ultima somma coincide con la fine dell'array.
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


def head_weights(network_dir):
    """Legge i parametri dei layer classifier dal checkpoint model.pt. Restituisce 2 liste in ordine di exit,
    una con le 8 matrici dei pesi (C, D) e una con gli 8 vettori di bias (C,)."""
    state_dict = torch.load(os.path.join(network_dir, "model.pt"), map_location="cpu", weights_only=True)
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


def head_logits(features, weights, biases):
    """Ricalcola i logits (N, 8, C) delle head con i pesi e i bias forniti.
    Riusa le feature salvate (N, 4352), così posso aggiornare i layer classifier senza rieseguire il backbone."""
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


def distillation_loss(features, teacher, weight, bias):
    """Misura quanto la head si discosta dal teacher, cioè dall'exit 9. Dalle feature (N, D) ricava le probabilità
    della head e le confronta con quelle del teacher (N, C). Restituisce la KL media, che vale 0 se coincidono."""
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


def fit_head(features, teacher, source_weight, source_bias, l2):
    """Adatta una head per imitare le probabilità del teacher (N, C) a partire dalle feature (N, D).
    Parte dai pesi originali. Restituisce i nuovi pesi (C, D), i bias (C,) e quante volte ha calcolato la loss."""
    # Con feature e teacher fissi, i logits dipendono dai pesi e dal bias tramite un layer Linear.
    anchor = torch.tensor(source_weight)
    weight = anchor.clone().requires_grad_()
    bias = torch.tensor(source_bias, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        """Calcola la loss e i gradienti per i pesi che L-BFGS sta provando. Restituisce la loss.
        La line search di L-BFGS può provare più soluzioni nello stesso step. Ogni tentativo costa MAC."""
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        # anchor resta una copia dei pesi iniziali. Più L2 è grande, più costa allontanarsene.
        # La penalty L2 si applica solo ai pesi, quindi il bias è libero di cambiare.
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


def adapt_heads(features, logits, fit_rows, held_rows, weights, biases):
    """Usa le feature (N, 4352) e i logits (N, 9, C) per adattare le 8 head e scegliere L2 per ciascuna.
    Restituisce i logits aggiornati (N, 9, C) e i MAC del fit. L'exit 9 rimane invariato."""
    # Uso come riferimento le probabilità dell'exit 9, (3000, C) per il fit e (1000, C) per l'holdout.
    fit_teacher = F.softmax(torch.from_numpy(logits[fit_rows, -1]), dim=1)
    held_teacher = F.softmax(torch.from_numpy(logits[held_rows, -1]), dim=1)
    new_weights, new_biases, fit_macs = [], [], 0
    fit_blocks, held_blocks = split_by_exit(features[fit_rows]), split_by_exit(features[held_rows])
    for fit_block, held_block, source_weight, source_bias in zip(fit_blocks, held_blocks, weights, biases):
        fit_block, held_block = torch.as_tensor(fit_block), torch.as_tensor(held_block)
        # Per confrontare i valori di L2 alla pari, ogni tentativo riparte dagli stessi pesi e bias originali.
        best_loss = None
        for l2 in L2_GRID:
            weight, bias, evaluations = fit_head(fit_block, fit_teacher, source_weight, source_bias, l2)
            # Per ogni tentativo conto 2 prodotti tra matrici, il forward per i logits e il backward per i pesi.
            fit_macs += evaluations * 2 * fit_block.shape[0] * fit_block.shape[1] * fit_teacher.shape[1]
            # Sull'holdout confronto solo la KL tra head e teacher.
            held_loss = distillation_loss(held_block, held_teacher, weight, bias).item()
            if best_loss is None or held_loss < best_loss:
                best_loss = held_loss
                best_weight, best_bias = weight, bias
        new_weights.append(best_weight.numpy())
        new_biases.append(best_bias.numpy())

    # Unisco i nuovi logits delle 8 head (N, 8, C) a quelli originali dell'exit 9 (N, 1, C).
    adapted = np.concatenate([head_logits(features, new_weights, new_biases), logits[:, -1:]], axis=1)
    return adapted, fit_macs
