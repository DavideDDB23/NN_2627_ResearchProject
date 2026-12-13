"""Confronta 5 metodi sugli stessi stream. Salva il risk e i savings al netto di audit e fit.
C indica il numero di classi del dataset."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import all_runs, fractions_of, load_logits, run_dir
from eesavings.data import CORRUPTIONS
from eesavings.online import Stream, disjoint_pools, simulate, ucb_lambda
from eesavings.scores import cost_aware_scores, fit_cost_aware

OUT_DIR = "outputs/online"
# Per ogni rete e tipo di shift genero 10 stream. Ciascuno inizia con 10.000 input clean e continua
# con 30.000 immagini shifted tutte alla stessa severity.
N_CLEAN, N_SHIFTED = 10000, 30000
SEVERITIES = [3, 5]
REPS = 10
METHODS = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware", "controller_maps_oracle"]
# pre copre gli ultimi 5.000 input clean. post_all include i 30.000 input dopo lo shift.
# post_last_10k mostra solo gli ultimi 10.000, così vedo come va il metodo dopo la fase iniziale.
# In ogni coppia l'indice iniziale è incluso e quello finale è escluso.
WINDOWS = {"pre": (5000, 10000), "post_all": (10000, 40000), "post_last_10k": (30000, 40000)}
BLOCK = 100
# STREAM_SEED dà a tutti i metodi le stesse immagini nello stesso ordine. AUDIT_SEED dà ai controller
# gli stessi numeri casuali per decidere gli audit. Gli audit effettivi possono cambiare perché i metodi
# possono uscire in punti diversi o usare probabilità di audit diverse.
STREAM_SEED, AUDIT_SEED = 0, 1


def job_name(run, domain):
    """Costruisce il nome dei file del job a partire da rete, corruption e severity."""
    dataset, regime, seed = run
    return f"{dataset}_{regime}_seed{seed}_{domain.replace(':', '_')}"


def load_domains(run, names):
    """Carica i logits di una rete sui dati clean e shifted. Per ogni dominio restituisce 2 gruppi separati,
    cal per scegliere la threshold (4000, 9, C) e logits per simulare lo stream (6000, 9, C)."""
    # Divido gli indici una volta sola. L'immagine clean e la sua versione shifted rimangono nello stesso gruppo.
    calibration_rows, stream_rows = disjoint_pools()
    base = {"logits": {}, "cal": {}}
    for name in names:
        if name == "clean":
            logits = load_logits(*run)
        else:
            corruption, severity = name.rsplit(":", 1)
            logits = load_logits(*run, corruption, int(severity))
        base["logits"][name] = logits[stream_rows]
        base["cal"][name] = logits[calibration_rows]
    return base


def method_spec(method, base, domain, clean_lam, run, fractions):
    """Prepara il metodo richiesto e restituisce le opzioni per simulate e la threshold iniziale.
    Tutti partono dal clean. Il metodo decide quali score usare, se aggiornare la threshold e se adattare le head."""
    if method == "clean_threshold":
        # Uso la threshold clean anche dopo lo shift per vedere cosa succede senza intervenire.
        return {"fixed": clean_lam}, clean_lam
    # Questo riferimento usa la threshold clean fino allo shift. Poi passa subito alla recalibrated threshold
    # su immagini del nuovo dominio diverse da quelle dello stream.
    if method == "recalibrated_threshold":
        return {"fixed": ucb_lambda(base["cal"][domain])}, clean_lam
    if method == "controller_cost_aware":
        # Imparo lo score cost-aware sulla validation clean. Durante lo stream aggiorno solo la threshold.
        # Se vedo un vantaggio già prima dello shift, non posso attribuirlo all'adaptation.
        models = fit_cost_aware(np.load(os.path.join(run_dir(*run), "preds", "val_logits.npy")))
        scores = {name: cost_aware_scores(models, base["logits"][name], fractions) for name in base["logits"]}
        # Calibro di nuovo sul clean perché i nuovi score hanno valori diversi dalla massima probabilità softmax.
        clean_scores = cost_aware_scores(models, base["cal"]["clean"], fractions)
        return {"scores": scores}, ucb_lambda(base["cal"]["clean"], scores=clean_scores)
    if method == "controller_maps_oracle":
        # Solo questa variante del controller sa quando inizia lo shift e da quel momento raccoglie dati per le maps.
        return {"adapt": True}, clean_lam
    # Senza opzioni extra il controller usa la massima probabilità softmax e aggiorna solo la threshold.
    return {}, clean_lam


def one_job(job):
    """Per una rete e un dominio simula tutti i metodi sugli stessi 10 stream.
    Salva le medie di risk e net savings per repetition e window. A severity 3 salva anche le curve nel tempo."""
    run, domain = job
    dataset, regime, seed = run
    fractions = fractions_of(dataset)
    stream = Stream(domain, N_CLEAN, N_SHIFTED, REPS, seed=STREAM_SEED)
    base = load_domains(run, stream.names)
    job_key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": domain}
    job_id = job_name(run, domain)
    clean_lam = ucb_lambda(base["cal"]["clean"])
    summary = []
    for method in METHODS:
        spec, threshold_init = method_spec(method, base, domain, clean_lam, run, fractions)
        out = simulate(stream, base, fractions, dataset, spec, threshold_init, seed=AUDIT_SEED)
        # Il costo include audit e fit nella window in cui avvengono. Il simulatore misura il risk su tutti gli input,
        # anche quando il controller non ha chiesto un audit.
        for rep in range(REPS):
            for window, (start, end) in WINDOWS.items():
                summary.append({**job_key, "method": method, "rep": rep, "window": window,
                                "net": 1.0 - out["cost"][rep, start:end].mean(),
                                "risk": out["z"][rep, start:end].mean()})
        # Per la Figure 3 divido ogni stream in block da 100 input. La media sugli axes 0 e 2 unisce le 10
        # repetitions e i 100 input di ciascun block, lasciando un valore per ogni momento della curva.
        if domain.endswith(":3"):
            curve_path = os.path.join(OUT_DIR, "curves", f"{job_id}_{method}.npz")
            os.makedirs(os.path.dirname(curve_path), exist_ok=True)
            curves = {key: values.reshape(REPS, -1, BLOCK).mean(axis=(0, 2)) for key, values in out.items()}
            np.savez_compressed(curve_path, **curves)

    path = os.path.join(OUT_DIR, "summary", f"{job_id}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(summary).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"{job_id} done", flush=True)


def collect(jobs):
    """Unisce i file dei singoli job. Salva le medie per window in online.csv.gz e le curve nel tempo
    a severity 3 in online_curves.csv.gz."""
    names = [job_name(run, domain) for run, domain in jobs]
    summary = pd.concat([pd.read_csv(os.path.join(OUT_DIR, "summary", f"{name}.csv")) for name in names])
    case = ["dataset", "regime", "seed", "domain", "method", "window"]
    # Faccio la media sulle 10 repetitions, tenendo separate le reti, le corruption, i metodi e le windows.
    table = summary.groupby(case, sort=False)[["net", "risk"]].mean().reset_index()
    os.makedirs("results", exist_ok=True)
    table.to_csv("results/online.csv.gz", index=False)

    curves = {}
    for ((dataset, _, _), domain), name in zip(jobs, names):
        if domain.endswith(":3"):
            for method in METHODS:
                with np.load(os.path.join(OUT_DIR, "curves", f"{name}_{method}.npz")) as data:
                    # Il costo è in frazioni della rete plain, quindi 1 meno il costo medio dà i net savings.
                    # La media di z è già la share di disagreements, cioè il risk.
                    curves.setdefault((dataset, method), []).append((1.0 - data["cost"], data["z"]))
    rows = []
    for (dataset, method), entries in curves.items():
        # Per ogni block faccio la media sulle reti e sulle corruption dello stesso dataset.
        # Restano 2 curve di 400 punti, 1 ogni 100 input. start indica l'input iniziale del block.
        net, risk = np.mean(entries, axis=0)
        rows += [{"dataset": dataset, "method": method, "start": block * BLOCK, "net": net_value, "risk": risk_value}
                 for block, (net_value, risk_value) in enumerate(zip(net, risk))]
    pd.DataFrame(rows).to_csv("results/online_curves.csv.gz", index=False)


def main():
    """Crea 1 job per rete, corruption e severity. Esegue in parallelo quelle mancanti e aggiorna le 2 tabelle.
    Con --force ripete anche i job che hanno già un CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    domains = [f"{corruption}:{severity}" for corruption in CORRUPTIONS for severity in SEVERITIES]
    jobs = [(run, domain) for run in all_runs() for domain in domains]
    pending = [job for job in jobs
               if args.force or not os.path.exists(os.path.join(OUT_DIR, "summary", f"{job_name(*job)}.csv"))]
    if pending:
        with Pool(args.workers) as pool:
            pool.map(one_job, pending, chunksize=1)
    collect(jobs)


if __name__ == "__main__":
    main()
