"""Misura la latenza su CPU con batch 1 e un thread intra-op di PyTorch. Cronometro il forward dal tensor pronto
fino ai logits dell'exit scelto, inclusi lo score e la decisione di uscita. Confronto tempo e MAC con la plain.
Uso le threshold UCB-WSR e le stesse 100 immagini dello split 0 sul clean e sulle 15 corruption a severity 3.
C conta le classi."""

import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eesavings.analysis import DATASETS, all_runs, fractions_of, run_dir
from eesavings.data import CORRUPTIONS, NUM_CLASSES, cifar_arrays, load_cifar_c, to_tensor_batch
from eesavings.models import FEATURE_DIMS, MultiExitResNet20
from eesavings.scores import fit_cost_aware
from eesavings.train import load_model
from run_offline import N_SPLITS, make_splits

RULES_FILE = "results/alternative_rules.csv.gz"
POMPONI_DIR = "outputs/verifiche_dicembre/alternative_rules/pomponi"
METHODS = ["plain", "max_softmax", "entropy", "patience", "agreement", "pomponi"]
N_IMAGES = 100
SEVERITY = 3
# Dopo il warmup alterno i metodi in ordine fisso per ridurre l'effetto di rallentamenti temporanei.
# Per ogni immagine e metodo tengo la mediana delle 3 misure.
REPEATS = 3
WARMUP = 5


def plain_forward(model, image):
    """Esegue la ResNet-20 plain su un'immagine (1, 3, 32, 32), senza head. Restituisce l'exit usato, sempre 9."""
    out = F.relu(model.bn1(model.conv1(image)))
    for block in model.blocks():
        out = block(out)
    model.fc(F.avg_pool2d(out, out.size(3)).flatten(1))
    return 9


def head_score(rule, index, logits, confidence, state, agreement):
    """Calcola lo score della head index (da 0 a 7) dai logits (1, C) e dalla confidence (1, 1).
    state conserva tra le head i dati di patience e agreement."""
    if rule == "max_softmax":
        return torch.softmax(logits, dim=1).max().item()
    if rule == "pomponi":
        return torch.sigmoid(confidence).item()
    if rule == "patience":
        prediction = logits.argmax().item()
        state["run"] = state["run"] + 1 if prediction == state["previous"] else 1
        state["previous"] = prediction
        return state["run"] / 8
    probabilities = torch.softmax(logits[0], dim=0)
    entropy = -(probabilities * torch.log(probabilities + 1e-12)).sum().item()
    if rule == "entropy":
        return min(1.0, 1.0 - entropy / math.log(len(probabilities)))
    # Agreement usa le feature di scores._history_features nello stesso ordine: 3 statistiche per ogni head vista,
    # poi il confronto della classe attuale con quella di ogni head precedente.
    prediction = logits.argmax().item()
    first, second = torch.topk(probabilities, 2).values.tolist()
    state["statistics"] += [math.log(first + 1e-12), first - second, entropy]
    features = np.array(state["statistics"] + [float(prediction == earlier) for earlier in state["predictions"]])
    state["predictions"].append(prediction)
    if isinstance(agreement[index], float):
        return agreement[index]
    mean, scale, coef, intercept = agreement[index]
    return 1.0 / (1.0 + math.exp(-(coef @ ((features - mean) / scale) + intercept)))


def early_exit_forward(model, image, rule, threshold, agreement):
    """Esegue un'immagine (1, 3, 32, 32) e si ferma alla prima head con score sopra threshold.
    Restituisce l'exit usato, da 1 a 9."""
    out = F.relu(model.bn1(model.conv1(image)))
    state = {"run": 0, "previous": None, "statistics": [], "predictions": []}
    for index, block in enumerate(model.blocks()):
        out = block(out)
        if index == 8:
            break
        head = model.heads[index]
        features = (head.alpha * head.max_pool(out) + (1 - head.alpha) * head.avg_pool(out)).flatten(1)
        # Calcolo sempre il layer confidence, come nel conteggio dei MAC. Solo Pomponi usa il suo output.
        confidence = head.confidence(features)
        if head_score(rule, index, head.classifier(features), confidence, state, agreement) > threshold:
            return index + 1
    model.fc(F.avg_pool2d(out, out.size(3)).flatten(1))
    return 9


def run_method(model, image, method, threshold, agreement):
    """Esegue un metodo su un'immagine e restituisce l'exit usato."""
    if method == "plain":
        return plain_forward(model, image)
    return early_exit_forward(model, image, method, threshold, agreement)


def agreement_weights(models):
    """Estrae (mean, scale, coef, intercept) per calcolare l'agreement senza chiamare predict_proba su una riga.
    Se il target di una head è costante, mantengo la probabilità restituita da fit_cost_aware."""
    return [model if isinstance(model, float)
            else (model[0].mean_, model[0].scale_, model[1].coef_[0], model[1].intercept_[0]) for model in models]


def load_pomponi(model, dataset, regime, seed):
    """Copia nei layer confidence delle 8 head i pesi allenati da alternative_rules.py."""
    saved = np.load(os.path.join(POMPONI_DIR, f"{dataset}_{regime}_seed{seed}.npz"))
    weights = np.split(saved["weights"], np.cumsum(FEATURE_DIMS)[:-1])
    with torch.no_grad():
        for head, weight, bias in zip(model.heads, weights, saved["biases"]):
            head.confidence.weight.copy_(torch.from_numpy(weight[None]))
            head.confidence.bias.fill_(float(bias))


def summarize(results):
    """Per dataset, dominio e metodo stampa il tempo medio per immagine, i savings di tempo rispetto alla plain
    e i savings in MAC con gli stessi exit."""
    results["domain"] = np.where(results.severity == 0, "clean", f"severity {SEVERITY}")
    lines = []
    for (dataset, domain), group in results.groupby(["dataset", "domain"]):
        fractions = fractions_of(dataset)
        plain_ms = group[group.method == "plain"].ms.mean()
        for method in METHODS[1:]:
            chosen = group[group.method == method]
            time_savings = 1 - chosen.ms.mean() / plain_ms
            mac_savings = 1 - fractions[chosen.exit.to_numpy() - 1].mean()
            lines.append({"dataset": dataset, "domain": domain, "method": method, "ms": chosen.ms.mean(),
                          "plain_ms": plain_ms, "time_savings": time_savings, "mac_savings": mac_savings})
    print(pd.DataFrame(lines).round(3).to_string(index=False))


def main():
    """Misura le 24 reti una alla volta, salva results/latency.csv.gz e stampa il riepilogo."""
    # Uso un thread intra-op di PyTorch sulla CPU.
    torch.set_num_threads(1)
    rows = make_splits(N_SPLITS)[0][2][:N_IMAGES]
    images = {}
    for dataset in DATASETS:
        images[dataset] = [("none", 0, to_tensor_batch(cifar_arrays(dataset)[1][rows], dataset))]
        for corruption in CORRUPTIONS:
            shifted = load_cifar_c(dataset, corruption)[SEVERITY - 1][rows]
            images[dataset].append((corruption, SEVERITY, to_tensor_batch(shifted, dataset)))
    # Sul clean uso la lambda clean. Su ogni corruption uso quella ricalibrata sulla stessa corruption.
    rules = pd.read_csv(RULES_FILE)
    rules = rules[(rules.bound == "wsr") & (rules.split == 0) & ((rules.method == "clean") | (
        (rules.method == "recalibrated_threshold") & (rules.severity == SEVERITY)))]
    lambdas = rules.set_index(["dataset", "regime", "seed", "rule", "corruption"])["lambda"]

    records = []
    with torch.inference_mode():
        for dataset, regime, seed in all_runs():
            network_dir = run_dir(dataset, regime, seed)
            model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
            model.eval()
            load_pomponi(model, dataset, regime, seed)
            agreement = agreement_weights(fit_cost_aware(np.load(os.path.join(network_dir, "preds", "val_logits.npy"))))
            for corruption, severity, batch in images[dataset]:
                # Prima del warmup uso lo stesso layout NCHW contiguo sul clean e su CIFAR-C.
                batch = batch.contiguous()
                thresholds = {rule: lambdas[dataset, regime, seed, rule, corruption] for rule in METHODS[1:]}
                thresholds["plain"] = None
                for _ in range(WARMUP):
                    for method in METHODS:
                        run_method(model, batch[:1], method, thresholds[method], agreement)
                for position, image_row in enumerate(rows):
                    image = batch[position:position + 1]
                    times, exits = {method: [] for method in METHODS}, {}
                    for _ in range(REPEATS):
                        for method in METHODS:
                            start = time.perf_counter()
                            exits[method] = run_method(model, image, method, thresholds[method], agreement)
                            times[method].append(time.perf_counter() - start)
                    for method in METHODS:
                        records.append({"dataset": dataset, "regime": regime, "seed": seed, "corruption": corruption,
                                        "severity": severity, "image": image_row, "method": method,
                                        "exit": exits[method], "ms": 1000 * float(np.median(times[method]))})
            print(f"done {dataset}/{regime}/seed{seed}", flush=True)

    results = pd.DataFrame(records)
    results.to_csv("results/latency.csv.gz", index=False)
    summarize(results)


if __name__ == "__main__":
    main()
