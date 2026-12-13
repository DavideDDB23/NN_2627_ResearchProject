"""Sceglie quando uscire dalla rete con Fast yet Safe. Softmax e UCB-WSR seguono metodj/RC-EENN.
N conta gli input, L gli exit, C le classi e K le threshold da provare. Lambda è la threshold comune agli exit."""

import numpy as np
from scipy.optimize import brentq


def softmax(x, axis=None):
    """Trasforma i logits in probabilità senza cambiare la shape. Lungo l'axis scelto la somma vale 1."""
    # Sottraggo il massimo per evitare l'overflow dell'esponenziale. Le probabilità finali restano le stesse.
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def conf_measures(logits):
    """Dai logits (N, L, C) ricava gli score (N, L). Per ogni input ed exit tiene la probabilità più alta."""
    return softmax(logits, axis=2).max(axis=2)


def first_exit(scores, threshold):
    """Dati gli score (N, 8), trova il primo exit che supera la threshold. Se lo score è uguale, prosegue.
    Restituisce indici da 0 a 7 per le head e 8 se devo arrivare all'exit 9.
    La shape è (N,) con una threshold e (K, N) se ne passo K insieme con shape (K, 1, 1)."""
    above = scores > threshold
    # Se nessuna head supera la threshold, argmax da solo darebbe 0 e ci farebbe uscire all'exit 1.
    return np.where(above.any(axis=-1), above.argmax(axis=-1), scores.shape[-1])


def ucb_wsr(x, delta, maxiters=1000, B=1, eps=1e-10):
    """Calcola un upper bound sul risk, cioè sulla probabilità di disagreement con l'exit 9.
    In x ho una loss per immagine di calibration, 1 se le classi sono diverse e 0 se coincidono.
    B è la loss massima, delta limita la probabilità di sottostimare il risk ed eps è il minimo valore provato."""
    n = x.shape[0]
    # Per evitare una varianza iniziale pari a 0 al denominatore, parto da 0,5 per la media e 0,25 per la varianza.
    muhat = (np.cumsum(x) + 0.5) / (1 + np.array(range(1, n + 1)))
    sigma2hat = (np.cumsum((x - muhat) ** 2) + 0.25) / (1 + np.array(range(1, n + 1)))
    # Per scegliere il peso nu[i] posso usare solo le loss già viste. Per questo sposto la varianza di una posizione.
    sigma2hat[1:] = sigma2hat[:-1]
    sigma2hat[0] = 0.25
    # Nel betting di WSR il capitale parte da 1 e cresce quando i dati vanno contro il risk ipotizzato.
    # Il peso nu regola quanto cambia a ogni immagine. Lo limito a 1/B per non far diventare negativo il capitale.
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2hat), 1 / B)

    def _Kn(mu):
        """Verifica se i dati permettono di scartare l'ipotesi che il risk sia almeno mu.
        Se il capitale supera 1/delta anche una sola volta, la funzione restituisce un valore positivo e scarto mu."""
        # Una loss sotto mu fa crescere il capitale, una sopra mu lo fa scendere. Sommo i log per evitare prodotti
        # troppo grandi o piccoli. Con max controllo se ho superato 1/delta in qualunque momento del test.
        return np.max(np.cumsum(np.log(1 - nu * (x - mu)))) + np.log(delta)

    # Se scarto un valore di mu, scarto anche tutti quelli più grandi.
    # Controllo prima gli estremi. Poi brentq cerca il punto in cui _Kn cambia segno, cioè l'upper bound sul risk.
    # Se non riesco a scartare nemmeno 1, restituisco il massimo. Se scarto già eps, mi fermo a quella precisione.
    if _Kn(1) < 0:
        return B
    if _Kn(eps) > 0:
        return eps
    return brentq(_Kn, eps, 1 - eps, maxiter=maxiters)


def ucb_lam(losses, epsilon, delta):
    """Sceglie l'indice dell'ultima threshold che supera il test prima del primo fallimento.
    Ogni riga di losses (K, n_cal) contiene le loss di una threshold su n_cal immagini di calibration.
    epsilon è il risk massimo ammesso. Se fallisce il primo test, l'indice 0 impone lambda = 1 e risk = 0."""
    # Nel fixed-sequence testing fisso l'ordine prima della calibration. Mi fermo appena l'upper bound è ≥ epsilon.
    # Per scegliere una threshold insicura dovrei superare per errore il test sulla prima con risk vero oltre epsilon.
    # Basta limitare a delta la probabilità di quell'errore. Per questo non divido delta per il numero di test.
    last_safe = 0
    for index, row in enumerate(losses):
        if ucb_wsr(row, delta) >= epsilon:
            break
        last_safe = index
    return last_safe
