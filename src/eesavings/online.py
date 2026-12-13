"""Simula immagini che arrivano una alla volta. Il controller aggiorna la threshold comune (lambda) per tenere
il disagreement con l'exit 9 vicino al valore scelto, EPS (epsilon). N conta gli input, C le classi e K le threshold."""

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.adaptation import MAX_ITER
from eesavings.analysis import EPS, LAMBDAS, consistency_losses, macs_of, ucb_index
from eesavings.fys import conf_measures, first_exit

# Divido le immagini in 3 pool senza sovrapposizioni. Lo shift cambia l'aspetto delle immagini.
# A T_SWITCH cambio pool. Se il fit è già finito, l'ultima window usa immagini mai viste nel fit.
N_CAL, N_ADAPT, N_EVAL = 4000, 3000, 3000
N_POOL = N_ADAPT + N_EVAL
T_SWITCH = 25000

# Dopo un early exit, con probabilità q faccio un audit, cioè continuo fino all'exit 9 per controllare la risposta.
# GAMMA (gamma) regola quanto il controller cambia la threshold a ogni input.
AUDIT_RATE = 0.05
GAMMA = 2e-4
# Durante l'adaptation aumento gli audit dal 5% al 25% per raccogliere prima le risposte dell'exit 9.
AUDIT_RATE_ADAPT = 0.25
N_TARGET = 3000
HOLDOUT_EVERY = 4
RESTART_TEST = 2.0


def disjoint_pools(n=10000, seed=0):
    """Divide gli indici delle 10.000 immagini usando il seed dato. Restituisce gli indici di calibration (4000,)
    e quelli dello stream (6000,), con il pool di adaptation prima di quello di evaluation."""
    order = np.random.default_rng(seed).permutation(n)
    calibration = order[:N_CAL]
    adaptation = order[N_CAL:N_CAL + N_ADAPT]
    evaluation = order[N_CAL + N_ADAPT:]
    return np.sort(calibration), np.concatenate([np.sort(adaptation), np.sort(evaluation)])


# Decido l'holdout una volta per immagine. Se la stessa immagine ricompare, tutte le copie finiscono
# nello stesso gruppo. Così evito di valutare le maps su immagini già usate per il fit.
HOLDOUT_RANK = np.random.default_rng(1).permutation(N_POOL)


def is_holdout(row):
    """Restituisce True se la riga del pool è riservata al controllo della threshold dopo il fit.
    Tengo da parte 1/4 delle 6.000 immagini. Quante volte le vedo nello stream dipende dai draws."""
    return HOLDOUT_RANK[row] % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


def apply_vector_scaling(logits, scale, bias):
    """Corregge i logits (N, 9, C) delle 8 head con un fattore e un bias per classe, entrambi (8, C).
    Restituisce la stessa shape e lascia invariato l'exit 9. Senza map restituisce i logits originali."""
    if scale is None:
        return logits
    mapped = logits.copy()
    # La stessa coppia di numeri vale per tutte le N immagini, ma cambia con la head e la classe.
    mapped[:, :8] = logits[:, :8] * scale + bias
    return mapped


def tables(logits, scale=None, bias=None, scores=None):
    """Prepara 2 tabelle dai logits (N, 9, C), applicando le maps se ci sono.
    Gli score (N, 8) servono per scegliere quando uscire. Le classi (N, 9) servono per confrontare le risposte."""
    mapped = apply_vector_scaling(logits, scale, bias)
    # All'exit 9 ci si ferma comunque. Per le 8 head uso gli score già forniti o la probabilità softmax più alta.
    if scores is None:
        scores = conf_measures(mapped[:, :8])
    return scores, mapped.argmax(axis=-1).astype(np.int16)


def fit_vector_scaling(logits, weights=None):
    """Impara a correggere i logits delle head per imitare le probabilità dell'exit 9.
    Usa i logits (N, 9, C) e, se presenti, i pesi delle immagini (N,). Restituisce 2 matrici (8, C),
    una per i fattori di scala e una per i bias, e il numero di volte in cui ha calcolato la loss."""
    torch.set_num_threads(1)
    # Tutte le head cercano di imitare lo stesso teacher, cioè le probabilità (N, C) dell'exit 9.
    teacher = F.softmax(torch.as_tensor(logits[:, 8], dtype=torch.float32), dim=1)
    if weights is not None:
        # Divido i pesi per la loro somma, così il totale è 1. La loss diventa una media pesata delle KL
        # delle singole immagini (KL self-normalized). Conta il peso relativo di ogni immagine.
        weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32)
    n_classes = logits.shape[2]
    # Parto con fattore 1 e bias 0. Prima del fit la map lascia i logits esattamente come sono.
    scales = np.ones((8, n_classes), np.float32)
    biases = np.zeros((8, n_classes), np.float32)
    evaluations = 0
    # Adatto una head alla volta. La KL misura quanto le sue probabilità si discostano da quelle del teacher.
    for head in range(8):
        head_logits = torch.as_tensor(np.ascontiguousarray(logits[:, head]), dtype=torch.float32)
        scale = torch.ones(n_classes, requires_grad=True)
        bias = torch.zeros(n_classes, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")

        def closure():
            """Restituisce la KL media e calcola i gradienti di scala e bias per il tentativo corrente.
            L-BFGS può provare più soluzioni prima di aggiornare i parametri. Conto ciascun tentativo."""
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad()
            log_probabilities = F.log_softmax(head_logits * scale + bias, dim=1)
            if weights is None:
                loss = F.kl_div(log_probabilities, teacher, reduction="batchmean")
            else:
                # Sommo sulle C classi per avere una loss per immagine (N,). Poi applico i pesi delle immagini.
                loss = (weights * F.kl_div(log_probabilities, teacher, reduction="none").sum(dim=1)).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        scales[head], biases[head] = scale.detach().numpy(), bias.detach().numpy()
    return scales, biases, evaluations


def fit_cost(evaluations, n_rows, n_classes, dataset):
    """Stima il costo delle maps dal numero di tentativi, immagini e classi. Divido i MAC del fit per quelli
    della rete originale (plain). Un costo di 1 equivale a un passaggio nella rete plain."""
    # Il 2 conta il calcolo della map e quello del gradiente per ogni tentativo.
    return evaluations * 2 * n_rows * n_classes / macs_of(dataset)[1]


def risk_at(logits, weights, scale, bias, threshold):
    """Applica le maps ai logits di holdout (N, 9, C) e prova la threshold su queste immagini.
    Restituisce il risk pesato e il suo standard error, una stima di quanto è incerto quel risk."""
    scores, predictions = tables(logits, scale, bias)
    exits = first_exit(scores, threshold)
    disagree = (predictions[np.arange(len(exits)), exits] != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    # Una riga pesa di più se rappresenta un tipo di input che osserviamo di rado.
    risk = float((normalized * disagree).sum())
    # Per lo standard error conto ogni scarto con il quadrato del suo peso. Le copie di una stessa immagine
    # contano come righe separate. Uso questa stima per decidere se ripartire, senza certificare il risk.
    return risk, float(np.sqrt(((disagree - risk) ** 2 * normalized ** 2).sum()))


def restart_lambda(logits, weights, fractions, scale, bias):
    """Sceglie da quale lambda ripartire dopo il fit. Prova tutte le threshold sui logits di holdout (N, 9, C).
    Tra quelle con risk pesato entro EPS restituisce quella con più savings pesati."""
    scores, predictions = tables(logits, scale, bias)
    # Aggiungo 2 axes di length 1 per confrontare ciascuna delle K threshold con tutti gli score (N, 8).
    exits = first_exit(scores, LAMBDAS[:, None, None])
    # In ogni cella (threshold, immagine) leggo la classe dell'exit scelto. La matrice ha shape (K, N).
    exit_predictions = predictions[np.arange(len(logits)), exits]
    disagree = (exit_predictions != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    # Faccio la media pesata sulle immagini, così per ogni threshold restano un risk e un valore di savings.
    risk = (disagree * normalized).sum(axis=1)
    savings = 1.0 - (fractions[exits] * normalized).sum(axis=1)
    # Assegno −inf alle threshold che superano EPS per escluderle dal confronto. Se nessuna fosse ammessa,
    # argmax prenderebbe la prima, lambda = 1. Qui è sempre ammessa perché tutti arrivano all'exit 9.
    best = int(np.argmax(np.where(risk <= EPS, savings, -np.inf)))
    return float(LAMBDAS[best])


def ucb_lambda(logits, scores=None):
    """Sceglie la threshold con UCB-WSR sui logits di calibration (N, 9, C) e sugli eventuali score (N, 8).
    Restituisce il valore di lambda con cui iniziare, dopo aver cercato il suo indice nella grid."""
    losses, _ = consistency_losses(logits, scores)
    return float(LAMBDAS[ucb_index(losses)])


class Stream:
    """Prepara uno stream di immagini per ogni repetition. Prima arrivano le immagini clean, poi quelle shifted."""

    def __init__(self, domain, n_clean, n_shifted, n_reps, seed):
        """Genera gli indici di n_reps stream usando lo stesso seed di partenza per tutti i metodi.
        Ogni riga di rows contiene n_clean + n_shifted indici. shift indica l'input in cui inizia lo shift."""
        self.names = ["clean", domain]
        self.shift = n_clean
        n_inputs = n_clean + n_shifted
        rng = np.random.default_rng(seed)
        # Estraggo con replacement. Dopo ogni draw l'immagine resta nel pool e può ricomparire.
        self.rows = rng.integers(N_ADAPT, size=(n_reps, n_inputs))
        # A T_SWITCH sostituisco gli indici rimanenti con draws dal pool di evaluation. Lo shift è già avvenuto.
        self.rows[:, T_SWITCH:] = N_ADAPT + rng.integers(N_EVAL, size=(n_reps, n_inputs - T_SWITCH))


def simulate(stream, base, fractions, dataset, method, threshold_init, seed):
    """Simula un metodo sullo stream usando i logits salvati, i costi per exit e la threshold iniziale.
    Restituisce 2 matrici (n_reps, n_inputs). Per ogni repetition e input, cost dice quanto ho speso
    e z vale 1 se la risposta scelta è diversa da quella dell'exit 9, altrimenti 0."""
    rng = np.random.default_rng(seed)
    n_reps, n_inputs = stream.rows.shape
    all_reps = np.arange(n_reps)
    # Ogni repetition ha le sue copie di score (n_reps, N_POOL, 8) e predictions (n_reps, N_POOL, 9).
    # Così le maps imparate in una repetition non cambiano le decisioni delle altre.
    custom_scores = method.get("scores", {})
    score_tables, prediction_tables = [], []
    for name in stream.names:
        scores, predictions = tables(base["logits"][name], scores=custom_scores.get(name))
        score_tables.append(np.broadcast_to(scores, (n_reps,) + scores.shape).copy())
        prediction_tables.append(np.broadcast_to(predictions, (n_reps,) + predictions.shape).copy())
    fixed_threshold = method.get("fixed")
    adapt = method.get("adapt", False)
    thresholds = np.full(n_reps, threshold_init, dtype=np.float64)
    # Misuro cost in frazioni della rete plain, compresi gli audit e il fit. I net savings sono 1 meno il costo medio.
    out = {key: np.zeros((n_reps, n_inputs), dtype=np.float32) for key in ["cost", "z"]}

    # Ogni repetition può finire il fit in un momento diverso. Tengo separati lo stato della raccolta,
    # le immagini per imparare le maps e quelle di holdout per decidere se cambiare la threshold.
    in_phase = np.zeros(n_reps, dtype=bool)
    fit_rows = [[] for _ in range(n_reps)]
    holdout_rows = [[] for _ in range(n_reps)]

    for t in range(n_inputs):
        # Con lo stesso indice di immagine leggo la versione clean prima dello shift e quella shifted dopo.
        domain = int(t >= stream.shift)
        if t == stream.shift:
            # I 2 riferimenti offline mantengono la threshold clean o passano a quella già calibrata sui dati shifted.
            if fixed_threshold is not None:
                thresholds[:] = fixed_threshold
            # Il metodo oracle conosce l'istante dello shift. Inizia subito a raccogliere i dati per le maps.
            in_phase[:] = adapt
        # A ogni passo leggo un'immagine per repetition. rows contiene gli indici di queste immagini nel pool.
        rows = stream.rows[:, t]

        # Abbino ogni repetition alla sua immagine e confronto gli 8 score con la sua threshold.
        # Se nessuno la supera, first_exit restituisce 8, cioè l'indice dell'exit 9.
        scores = score_tables[domain][all_reps, rows]
        predictions = prediction_tables[domain][all_reps, rows]
        exits = first_exit(scores, thresholds[:, None])
        # Per valutare il metodo il simulatore conosce sempre il disagreement reale. Il controller ha meno informazioni.
        # Se esce prima, scopre il risultato solo con un audit. Se arriva all'exit 9, sa già che il disagreement è 0.
        disagree = predictions[all_reps, exits] != predictions[:, 8]
        out["z"][:, t] = disagree
        out["cost"][:, t] = fractions[exits]
        # I 2 metodi a threshold fissa non fanno audit né aggiornamenti online.
        if fixed_threshold is not None:
            continue

        audit_rate = np.where(in_phase, AUDIT_RATE_ADAPT, AUDIT_RATE)
        audited = (rng.random(n_reps) < audit_rate) & (exits < 8)
        # L'audit riprende il calcolo da dove mi ero fermato. Sostituisco il costo con quello dell'exit 9
        # per evitare di pagare 2 volte i block già fatti. La risposta valutata rimane quella anticipata.
        out["cost"][audited, t] = fractions[8]
        # Per un early exit, A vale 1 se faccio l'audit e Z vale 1 se le 2 risposte sono diverse.
        # A parità di input e decisione, A ha media q. Divido per q perché così A·Z/q ha media Z.
        # Con q = 5% ogni disagreement osservato pesa 20. Se riduco q faccio meno audit ma ciascun disagreement
        # osservato pesa di più. Quando Z = 1 la stima oscilla di più tra i trial, cioè aumenta la varianza.
        estimate = audited * disagree / audit_rate
        # Se osservo un disagreement alzo lambda, così sarà più difficile uscire presto. Altrimenti la abbasso di poco,
        # senza scendere sotto 0. Se supera 1, tutti arrivano in fondo e lambda cala di GAMMA × EPS a ogni passo.
        # Il controller cerca di tenere il risk vicino a EPS. Non dà la garanzia della calibration offline.
        thresholds = np.maximum(0.0, thresholds + GAMMA * (estimate - EPS))
        if not adapt:
            continue

        # Per imparare le maps mi servono i logits dell'exit 9. Li ho solo se ci arrivo o se faccio un audit.
        for rep in np.flatnonzero((audited | (exits == 8)) & in_phase):
            row = int(rows[rep])
            # π è la probabilità di vedere i logits dell'exit 9. Vale 1 se ci arrivo comunque e q se esco prima.
            # Uso il peso 1/π per compensare gli early exit che non osservo. Con audit al 25% una riga con audit pesa 4,
            # una che arriva da sola all'exit 9 pesa 1.
            weight = 1.0 / audit_rate[rep] if audited[rep] else 1.0
            # La riga riservata all'holdout non deve contare tra le 3.000 osservazioni usate per il fit.
            if is_holdout(row):
                holdout_rows[rep].append((row, weight))
                continue

            fit_rows[rep].append((row, weight))
            if len(fit_rows[rep]) < N_TARGET:
                continue

            # Avvio il fit appena ho 3.000 osservazioni. La stessa immagine può contare più volte.
            logits = base["logits"][stream.names[domain]]
            indices, weights = zip(*fit_rows[rep])
            scale, bias, evaluations = fit_vector_scaling(logits[list(indices)], np.array(weights))
            # Conto il costo del fit in questa window. Solo dal passo successivo uso le nuove maps.
            out["cost"][rep, t] += fit_cost(evaluations, N_TARGET, logits.shape[2], dataset)
            # Per velocizzare la simulazione aggiorno in una volta sola le predictions di tutto il pool.
            # Ho imparato le maps solo dagli input già arrivati. Le decisioni passate non cambiano.
            score_tables[domain][rep], prediction_tables[domain][rep] = tables(logits, scale, bias)

            # Controllo se con le nuove maps la threshold attuale porta il risk a più di 2 standard error da EPS.
            # Riparto anche se il risk è troppo basso, perché potrei uscire prima. Uso lo stesso holdout per decidere
            # se ripartire e per scegliere lambda. Questo controllo non certifica la nuova threshold.
            if holdout_rows[rep]:
                indices, weights = zip(*holdout_rows[rep])
                held_logits = logits[list(indices)]
                held_weights = np.array(weights)
                risk, standard_error = risk_at(held_logits, held_weights, scale, bias, thresholds[rep])
                if abs(risk - EPS) > RESTART_TEST * standard_error:
                    thresholds[rep] = restart_lambda(held_logits, held_weights, fractions, scale, bias)
            # Posso iniziare la raccolta solo allo shift. Chiudendola qui faccio al massimo un fit per repetition.
            in_phase[rep] = False
    return out
