"""Misura quanti savings restano dopo lo shift e quanti ne recupero adattando le head.
EPS (epsilon) è il limite sul risk. Delta limita la probabilità di scegliere una regola con risk vero oltre EPS."""

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS, EPS

KEYS = ["dataset", "regime", "seed", "corruption", "severity", "split"]


def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    """Stima quanto è incerta la share di savings clean conservata dopo la recalibration.
    Ripete n_boot volte il confronto tra dati shifted e clean, estraendo di nuovo reti e dati con replacement.
    Restituisce gli estremi del bootstrap interval al 95%."""
    # cube contiene i savings dopo lo shift (regimi, seed, corruption, split). Nel clean manca l'axis delle corruption.
    n_regimes, n_seeds, n_corruptions, n_splits = cube.shape
    # A ogni repetition estraggo le corruption e gli split una volta sola per tutte le reti. Così un caso difficile
    # per più reti rimane lo stesso per tutte. Con il replacement, un caso può comparire più volte o non comparire mai.
    # Estraggo i seed dentro ciascun regime per dare sempre lo stesso peso ai 4 regimi.
    corruption_draws = rng.integers(0, n_corruptions, size=(n_boot, n_corruptions))
    split_draws = rng.integers(0, n_splits, size=(n_boot, n_splits))
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_regimes, n_seeds))
    regimes = np.arange(n_regimes)[:, None]
    ratios = np.empty(n_boot)
    for replica in range(n_boot):
        # Faccio la media sui dati estratti. In shifted e reference resta un valore per rete, con i regimi sulle righe
        # e i seed sulle colonne. Uso gli stessi split prima e dopo lo shift.
        shifted = cube[:, :, corruption_draws[replica]][:, :, :, split_draws[replica]].mean(axis=(2, 3))
        reference = clean[:, :, split_draws[replica]].mean(axis=2)
        seeds = seed_draws[replica]
        # shifted[regimes, seeds] prende in ogni riga solo le colonne estratte per quel regime, anche più volte.
        # In reference scelgo le stesse reti. Le 2 somme hanno lo stesso numero di termini, quindi il loro ratio
        # è anche il ratio tra le 2 medie.
        ratios[replica] = shifted[regimes, seeds].sum() / reference[regimes, seeds].sum()
    # Lascio fuori il 2,5% dei ratios più bassi e il 2,5% più alti. Resta il 95% centrale.
    return np.percentile(ratios, [2.5, 97.5])


def by_severity(table, columns):
    """Raggruppa le righe per dataset e severity e restituisce la media di ciascuna colonna richiesta."""
    return table.groupby(["dataset", "severity"])[columns].mean()


def recovery_table(results, min_drop=0.01):
    """Misura la recovery, cioè quanta parte del drop dei savings si recupera adattando le head.
    Per dataset e regime restituisce la median, la share di casi con recovery almeno del 25%
    e il numero di seed che raggiungono quel traguardo in almeno metà dei casi."""
    run_keys = ["dataset", "regime", "seed", "split"]
    # Per le head adattate ho solo 3 split. Uso gli stessi 3 anche per il clean e la recalibration,
    # così la differenza tra metodi non dipende da quali immagini sono finite in ciascun gruppo.
    splits = results.loc[results.method == "head_adaptation", run_keys].drop_duplicates()
    matched = results.merge(splits, on=run_keys)
    network = ["dataset", "regime", "seed"]
    clean = matched[matched.method == "clean"].groupby(network).savings.mean()
    shifted = matched[matched.method.isin(["recalibrated_threshold", "head_adaptation"])]
    # Per ogni rete, corruption e severity la pivot affianca i 2 metodi. Ogni cella è la media sui 3 split.
    paired = shifted.pivot_table(index=network + ["corruption", "severity"], columns="method",
                                 values="savings").reset_index()
    paired = paired.merge(clean.rename("clean"), on=network)
    # Il drop da recuperare è la differenza tra i savings clean e quelli che restano dopo la recalibration.
    paired["drop"] = paired.clean - paired.recalibrated_threshold
    # Considero le severity da 3 a 5. Scarto i drop sotto 1 punto percentuale perché dividere per un valore
    # quasi nullo farebbe sembrare enorme anche un piccolo gain.
    severe = paired[(paired.severity >= 3) & (paired["drop"] >= min_drop)].copy()
    # Se perdo 10 punti di savings e con le head ne recupero 3, la recovery è il 30%.
    severe["recovery"] = (severe.head_adaptation - severe.recalibrated_threshold) / severe["drop"]
    severe["quarter"] = severe.recovery >= 0.25
    table = severe.groupby(["dataset", "regime"]).agg(median=("recovery", "median"), share_quarter=("quarter", "mean"))
    # Controllo anche i seed separatamente. Una buona media può nascondere un vantaggio concentrato in 1 seed.
    share_by_seed = severe.groupby(["dataset", "regime", "seed"]).quarter.mean()
    table["seeds_passing"] = (share_by_seed >= 0.5).groupby(["dataset", "regime"]).sum()
    return table


def main():
    """Legge offline.csv.gz e cifar101.csv e stampa risk, savings, error types, recovery e payback.
    Riusa le misure salvate. Per controllare i numeri non serve allenare di nuovo le reti."""
    results = pd.read_csv("results/offline.csv.gz")

    print("1. clean_threshold mean consistency risk by severity:")
    clean_threshold_rows = results[results.method == "clean_threshold"]
    print(clean_threshold_rows.groupby(["dataset", "severity"]).risk.mean().unstack().round(3).to_string())

    print("\n2. recalibrated_threshold share of clean savings retained (95% hierarchical bootstrap CI):")
    for dataset in DATASETS:
        subset = results[results.dataset == dataset]
        # Ordino le righe per regime e seed. Dopo aver tolto i nomi delle righe, la stessa posizione deve ancora
        # indicare la stessa rete nel clean e nei dati shifted.
        clean_table = (
            subset[subset.method == "clean"]
            .set_index(["regime", "seed", "split"])
            .savings.unstack("split")
            .sort_index()
        )
        n_regimes = clean_table.index.get_level_values("regime").nunique()
        n_seeds = clean_table.index.get_level_values("seed").nunique()
        n_splits = clean_table.shape[1]
        # Ogni rete è una coppia (regime, seed). Separo i 2 indici per poter estrarre i seed dentro ogni regime.
        clean_array = clean_table.to_numpy().reshape(n_regimes, n_seeds, n_splits)
        clean_savings = clean_array.mean()
        for severity in [3, 5]:
            shifted = subset[(subset.method == "recalibrated_threshold") & (subset.severity == severity)]
            n_corruptions = shifted.corruption.nunique()
            cube = shifted.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split").sort_index()
            cube_array = cube.to_numpy().reshape(n_regimes, n_seeds, n_corruptions, n_splits)
            recalibrated_savings = cube_array.mean()
            # La retained share dice quanta parte dei savings clean resta dopo lo shift. Prima calcolo le 2 medie
            # dando lo stesso peso a ogni rete, poi divido quella dopo lo shift per quella sul clean.
            share = recalibrated_savings / clean_savings
            low, high = hierarchical_bootstrap(cube_array, clean_array, np.random.default_rng(0))
            print(f"   {dataset:8s} severity {severity}: recalibrated_threshold {recalibrated_savings:.3f} / clean "
                  f"{clean_savings:.3f} = {share:.3f} [{low:.3f}, {high:.3f}] ({share:.0%} [{low:.0%}, {high:.0%}])")

    # La severity 0 indica il clean. E1_share è la share di disagreements in cui solo l'early exit sbaglia (harmful share).
    # Divido la frequency media di E1 per il risk medio perché entrambi sono calcolati su tutte le immagini.
    recalibrated = results[results.method.isin(["clean", "recalibrated_threshold"])]
    table = by_severity(recalibrated, ["risk", "E1", "E2", "E3", "acc9"])
    table["E1_share"] = table.E1 / table.risk
    print(f"\n3. Consistency risk decomposition at recalibrated_threshold (eps = {EPS}):")
    print(table.round(3).to_string())

    # Con un disagreement posso perdere una risposta corretta (E1), guadagnarla (E2) o sbagliare a entrambi gli exit (E3).
    # Il risk conta tutti e 3 i casi. Il drop di accuracy G = E1 − E2 può stare entro EPS anche se il risk lo supera.
    clean_threshold = clean_threshold_rows.assign(G=clean_threshold_rows.E1 - clean_threshold_rows.E2)
    recalibration_cost = clean_threshold.groupby(["dataset", "severity"]).agg(
        clean_threshold_risk_above_eps=("risk", lambda risk: (risk > EPS).mean()),
        clean_threshold_gap_within_eps=("G", lambda gap: (gap <= EPS).mean()))
    shifted = by_severity(recalibrated[recalibrated.severity > 0], ["savings", "acc"])
    kept = by_severity(clean_threshold, ["savings", "acc"])
    recalibration_cost["clean_threshold_savings"] = kept.savings
    # Confronto la nuova threshold con quella clean. Se ricalibrare costa savings ma migliora l'accuracy,
    # con questi segni entrambe le differenze sono positive.
    recalibration_cost["savings_lost_by_recalibrating"] = kept.savings - shifted.savings
    recalibration_cost["accuracy_gained_by_recalibrating"] = shifted.acc - kept.acc
    print("\n4. Cost of recalibrating (recalibrated_threshold against clean_threshold):")
    print(recalibration_cost.round(3).to_string())

    print("\n5. head_adaptation recovery of the clean - recalibrated_threshold savings drop (severity >= 3): median,")
    print("   share of cases >= 0.25, seeds where that share is >= 0.5:")
    print(recovery_table(results).round(3).to_string())

    # Per il payback a severity 3 confronto le head adattate con la sola recalibration sulla stessa rete,
    # corruption e split. Qui uso anche i casi con drop piccoli, esclusi dal calcolo della recovery.
    severity3 = results[results.severity == 3]
    paired = severity3[severity3.method == "head_adaptation"].merge(
        severity3[severity3.method == "recalibrated_threshold"], on=KEYS, suffixes=("", "_recalibrated"))
    payback = paired.groupby("dataset").agg(recalibrated_threshold=("savings_recalibrated", "mean"),
                                            head_adaptation=("savings", "mean"),
                                            adaptation_forwards=("adaptation_forwards", "mean"))
    payback["gain"] = payback.head_adaptation - payback.recalibrated_threshold
    # Il payback dice quanti nuovi input servono per ripagare il fit e i passaggi in più fino all'exit 9.
    # Divido il costo iniziale medio per il gain medio per input, supponendo che duri nel tempo.
    # Se il gain è 0 o negativo non recupero mai la spesa, quindi il payback è infinito.
    payback["payback_inputs"] = (payback.adaptation_forwards / payback.gain).where(payback.gain > 0, np.inf)
    print("\n6. head_adaptation payback at severity 3 (12 networks x 15 corruptions x 3 splits per dataset):")
    print(payback.round(3).to_string())

    print("\n7. CIFAR-10.1 (natural shift, mean over the 12 CIFAR-10 networks):")
    natural = pd.read_csv("results/cifar101.csv").mean(numeric_only=True)
    print(f"   clean_threshold risk {natural.clean_threshold_risk:.3f}; recalibrated_threshold savings "
          f"{natural.recalibrated_shifted:.3f} / clean {natural.recalibrated_clean:.3f} = "
          f"{natural.recalibrated_shifted / natural.recalibrated_clean:.0%}; savings gained by the offline maps "
          f"{natural.maps_gain:.3f}")

    clean = results[results.method == "clean"]
    # Il risk misurato sul sample di evaluation può superare EPS per caso anche se il risk vero è entro il limite.
    # La frequency di questi superamenti non stima delta. Delta limita la probabilità di scegliere
    # una threshold con risk vero oltre EPS quando cambia il sample di calibration.
    above = (clean.risk > EPS).groupby(clean.dataset).agg(above_eps="sum", trials="size")
    print("\n8. Certificate check on clean data: trials (12 networks x 5 splits) with evaluation risk above eps:")
    print(above.to_string())


if __name__ == "__main__":
    main()
