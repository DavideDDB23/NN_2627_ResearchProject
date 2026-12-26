"""Confronta i metodi sugli stessi stream. Il bootstrap stima l'incertezza sulla differenza media di net savings."""

import numpy as np
import pandas as pd

CASE = ["dataset", "regime", "seed", "domain", "severity"]
BOOTSTRAP_SAMPLES = 2000


def bootstrap_interval(table, samples=BOOTSTRAP_SAMPLES, seed=0):
    """Parte da una tabella di differenze tra 2 metodi, con le reti sulle righe e le corruption sulle colonne.
    Restituisce i 2 estremi del bootstrap interval al 95% sulla differenza media."""
    values = table.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for sample in range(samples):
        # È un bootstrap a 2 vie. Estraggo intere righe e intere colonne, separatamente e con replacement.
        # Così i risultati di una stessa rete o corruption restano insieme. Una riga o colonna può ripetersi.
        rows = rng.integers(values.shape[0], size=values.shape[0])
        columns = rng.integers(values.shape[1], size=values.shape[1])
        # np.ix_ prende tutti gli incroci tra le righe e le colonne estratte, anche se hanno lunghezze diverse.
        means[sample] = np.mean(values[np.ix_(rows, columns)])
    # I 2 percentiles racchiudono il 95% centrale delle medie ottenute con il bootstrap.
    return np.percentile(means, [2.5, 97.5])


def print_paired(table, comparisons):
    """Per ogni confronto richiesto stampa la differenza media tra i metodi A e B nella stessa window.
    Una differenza positiva di net savings significa che A risparmia più di B."""
    for method_a, method_b, window in comparisons:
        means = table[table.window == window].set_index(CASE + ["method"])[["net", "risk"]]
        # Sottraggo B da A prima del bootstrap. Così ogni differenza confronta la stessa rete sugli stessi input.
        difference = (means.xs(method_a, level="method") - means.xs(method_b, level="method")).reset_index()
        print(f"   {method_a} - {method_b}, window {window}:")
        for (dataset, severity), group in difference.groupby(["dataset", "severity"]):
            # Per ogni dataset e severity la pivot ha 12 righe, una per rete, e 15 colonne, una per corruption.
            # Ogni cella contiene la differenza dei net savings medi sulle 10 repetitions.
            low, high = bootstrap_interval(group.pivot(index=["regime", "seed"], columns="domain", values="net"))
            # Se il bootstrap interval include 0, resta incerto quale metodo convenga. I 2 metodi potrebbero differire.
            # pos è la share di casi in cui A risparmia di più. Se drisk è positivo, A ha anche più disagreements in media.
            print(f"      {dataset:8s} sev {severity}: {group.net.mean():+.4f} [{low:+.4f}, {high:+.4f}] "
                  f"(pos {(group.net > 0).mean():.2f}, drisk {group.risk.mean():+.4f})")


def main():
    """Legge online.csv.gz e stampa risk e net savings per metodo prima e dopo lo shift.
    Poi confronta le coppie di metodi indicate, separando i risultati per dataset e severity."""
    results = pd.read_csv("results/online.csv.gz")
    # Il nome del dominio contiene sia la corruption sia la severity. Estraggo il numero dopo i 2 punti.
    results["severity"] = results.domain.str.split(":").str[1].astype(int)
    print("Step shift (24 networks, 15 corruptions, 10 repetitions):")
    windows = ["pre", "post_all", "post_last_10k"]
    for column in ["net", "risk"]:
        table = results.groupby(["dataset", "severity", "method", "window"])[column].mean().unstack("window")
        print(f"\n   {column}\n" + table[windows].round(4).to_string())

    print("\n   Paired comparisons (95% two-way bootstrap over networks and corruptions):")
    # pre permette di vedere vantaggi già presenti sul clean. post_all include i costi di audit e fit dopo lo shift.
    # post_last_10k considera solo gli ultimi 10.000 input. Da sola non dice se il fit si è ripagato.
    print_paired(results, [("controller_maps_oracle", "controller", "post_all"),
                           ("controller_maps_oracle", "controller", "post_last_10k"),
                           ("controller_cost_aware", "controller", "pre"),
                           ("controller_cost_aware", "controller", "post_all"),
                           ("controller_cost_aware", "controller", "post_last_10k"),
                           ("controller_cost_aware", "controller_maps_oracle", "post_all"),
                           ("controller_cost_aware", "controller_maps_oracle", "post_last_10k")])


if __name__ == "__main__":
    main()
