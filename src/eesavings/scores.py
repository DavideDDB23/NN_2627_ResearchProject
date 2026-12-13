"""Lo score cost-aware valuta se conviene uscire in base alla probabilità di disagreement con l'exit 9 e ai MAC risparmiati.
Lo imparo sulla validation clean e poi lo tengo fisso. N conta le immagini e C le classi."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


def output_statistics(logits):
    """Riassume i logits (N, C) di una head con 3 feature per immagine (N, 3).
    Restituisce il log della probabilità top-1, il margin (top-1 meno top-2) e l'entropy."""
    probabilities = softmax(logits, axis=1)
    # Ordino le probabilità in ordine crescente, così trovo le 2 più alte nelle ultime 2 colonne.
    ordered = np.sort(probabilities, axis=1)
    # L'entropy è bassa quando quasi tutta la probabilità va a una classe e alta quando è distribuita su molte.
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    return np.stack([np.log(ordered[:, -1] + 1e-12), ordered[:, -1] - ordered[:, -2], entropy], axis=1)


def _history_features(logits):
    """Dai logits (N, 9, C) prepara una matrice di feature per ciascuna delle 8 head.
    Uso solo le feature disponibili quando arrivo a quella head, senza guardare gli exit successivi."""
    statistics = [output_statistics(logits[:, exit_index]) for exit_index in range(8)]
    predictions = logits.argmax(axis=2)
    features = []
    for exit_index in range(8):
        # All'exit l (da 1 a 8) ho 3 valori per ciascuno degli l exit visti. Confronto anche la classe attuale
        # con quella di ciascuno dei precedenti l−1 exit. In tutto sono 3l + (ℓ−1) = 4l−1 colonne per immagine.
        agreements = [(predictions[:, exit_index] == predictions[:, earlier]).astype(float)[:, None]
                      for earlier in range(exit_index)]
        features.append(np.concatenate(statistics[:exit_index + 1] + agreements, axis=1))
    return features


def fit_cost_aware(val_logits):
    """Usa i logits di validation (N, 9, C) per stimare quanto è probabile che ogni head concordi con l'exit 9.
    Restituisce 8 modelli, 1 per head. Se il target è costante uso quel valore al posto del modello."""
    features = _history_features(val_logits)
    predictions = val_logits.argmax(axis=2)
    # Il target vale 1 se la head e l'exit 9 scelgono la stessa classe, 0 altrimenti. La shape è (N, 8).
    # Uso l'exit 9 per costruire gli esempi di training. Nello stream posso calcolare lo score prima di arrivarci.
    agree = (predictions[:, :8] == predictions[:, 8:9]).astype(int)
    models = []
    for exit_index in range(8):
        target = agree[:, exit_index]
        # Per il fit della logistic regression servono sia esempi con target 1 sia esempi con target 0.
        # Se il target è sempre uguale, uso quel valore come probabilità di agreement per tutti gli input.
        if target.min() == target.max():
            models.append(float(target[0]))
            continue
        # StandardScaler porta le feature sulla stessa scala, così la penalty L2 non dipende dalle unità di misura.
        # In LogisticRegression, C regola la penalty L2. Più C è alto, meno la loss penalizza i pesi grandi.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        models.append(model.fit(features[exit_index], target))
    return models


def cost_aware_scores(models, logits, fractions):
    """Combina le stime degli 8 modelli con i costi per exit, espressi come frazioni della rete plain.
    Dai logits (N, 9, C) restituisce gli score (N, 8). Più lo score è alto, più conviene uscire qui."""
    features = _history_features(logits)
    probabilities = np.empty((len(logits), 8))
    for index, model in enumerate(models):
        if isinstance(model, float):
            probabilities[:, index] = model
        else:
            # La colonna 1 è la probabilità della classe 1, cioè che la head dia la stessa risposta dell'exit 9.
            probabilities[:, index] = model.predict_proba(features[index])[:, 1]
    # multiplier divide i MAC che risparmierei all'exit 1 per quelli che risparmio uscendo qui.
    # In entrambi i casi il riferimento è l'exit 9. Il ratio parte da 1 e cresce a ogni head.
    multiplier = (fractions[8] - fractions[0]) / (fractions[8] - fractions[:8])
    # Lo score scende quando cresce il disagreement previsto per MAC risparmiato.
    # A parità di threshold, se resta poco da risparmiare chiedo più sicurezza. clip tiene lo score tra 0 e 1.
    return np.clip(1.0 - (1.0 - probabilities) * multiplier, 0.0, 1.0).astype(np.float32)
