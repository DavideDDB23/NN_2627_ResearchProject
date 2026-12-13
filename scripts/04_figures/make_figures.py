"""Disegna le 3 figure a partire dalle tabelle in results/. EPS (epsilon) è il risk che voglio rispettare.
Lambda è la threshold che lo score di una head deve superare per uscire prima."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from eesavings.analysis import DATASETS, EPS, REGIMES

OUT_DIR = "docs/figures"
# Per le curve online ho una media ogni 100 input. Nel plot raggruppo 5 medie per avere un punto ogni 500.
BLOCK = 100
STEP = 500
DATASET_TITLES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

# Ogni metodo mantiene lo stesso nome e lo stesso colore in tutte le figure.
METHOD_COLOR = {"clean_threshold": "#ec4647", "recalibrated_threshold": "#008a17", "head_adaptation": "#6a4ce2",
                "controller": "#257de0", "controller_cost_aware": "#f2a600", "controller_maps_oracle": "#00b894"}
METHOD_LABEL = {
    "clean_threshold": "clean_threshold: clean λ kept under shift",
    "recalibrated_threshold": "recalibrated_threshold: λ recalibrated on the shifted data",
    "head_adaptation": "head_adaptation: heads 1-8 adapted, then λ recalibrated",
    "controller": "controller: λ updated online from 5% audits",
    "controller_cost_aware": "controller_cost_aware: controller with cost-aware exit scores",
    "controller_maps_oracle": "controller_maps_oracle: controller + logit maps fitted from the shift",
}


def title_above_legend(fig, legend, text):
    """Aggiunge il title sopra la legend, lasciando 1 spazio pari all'1% dell'altezza della figure."""
    # Disegno la figure una prima volta per misurare dove finisce la legend. Converto la posizione da pixel
    # a frazione dell'altezza della figure, così il title resta vicino alla legend anche se cambiano le dimensioni.
    fig.canvas.draw()
    legend_top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
    fig.suptitle(text, y=legend_top + 0.01, va="bottom", fontsize=9.5)


def fig1_offline_savings(results):
    """Salva la Figure 1. Dai risultati offline confronta i savings a threshold fissa, dopo la recalibration
    e dopo l'adaptation delle head. Ogni panel mostra come cambiano con la severity."""
    groups = ["dataset", "regime", "method", "severity"]
    # A parità di metodo, dataset, regime e severity ogni seed ha lo stesso numero di righe. Nella media pesano uguale.
    table = results[results.method != "head_adaptation"].groupby(groups).savings.mean().reset_index(name="value")
    clean = table[table.method == "clean"]
    # Prima dello shift le 2 regole usano la stessa threshold. Duplico il punto clean solo per far partire
    # entrambe le curve dalla stessa misura a severity 0.
    table = pd.concat([table[table.method != "clean"], clean.assign(method="clean_threshold"),
                       clean.assign(method="recalibrated_threshold")])
    table = table.sort_values(groups)

    # Ho 5 split per la recalibration e 3 per le head adattate. Per misurare il gain confronto
    # i 2 metodi sulla stessa rete, corruption e severity e solo sui 3 split che hanno in comune.
    key = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    adapted = results[results.method == "head_adaptation"].set_index(key).savings
    recalibrated = results[results.method == "recalibrated_threshold"].set_index(key).savings
    # reindex abbina a ogni prova con le head adattate la riga corrispondente della recalibration.
    # Prima sottraggo i savings della coppia, poi faccio la media delle differenze.
    gain = (adapted - recalibrated.reindex(adapted.index)).reset_index(name="gain").groupby(
        ["dataset", "regime", "severity"]
    ).gain.mean().reset_index()
    adapted_curve = table[table.method == "recalibrated_threshold"].merge(gain, on=["dataset", "regime", "severity"],
                                                                          how="left")
    # La curva viola parte dalla media sui 5 split recalibrated e aggiunge il gain medio sui 3 comuni.
    # Sul clean non adatto le head. Con fillna(0) il gain è 0 e le 3 curve partono dallo stesso punto.
    adapted_curve["value"] = adapted_curve.value + adapted_curve.gain.fillna(0.0)
    table = pd.concat([table, adapted_curve.drop(columns="gain").assign(method="head_adaptation")], ignore_index=True)

    methods = ["clean_threshold", "recalibrated_threshold", "head_adaptation"]
    with plt.rc_context(PLOT_RC):
        # Nella grid 2 × 4 ogni riga è un dataset e ogni colonna un regime di training.
        fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey="row")
        for row_index, dataset in enumerate(DATASETS):
            for col_index, regime in enumerate(REGIMES):
                ax = axes[row_index, col_index]
                for method in methods:
                    subset = table[(table.dataset == dataset) & (table.regime == regime) & (table.method == method)]
                    ax.plot(subset.severity, subset.value, color=METHOD_COLOR[method], marker="o", ms=4.2,
                            mec="white", mew=1.0)
                ax.axhline(0, color=AXIS, lw=0.8)
                ax.set_title(f"{DATASET_TITLES[dataset]} · {regime}", pad=4)
                if col_index == 0:
                    ax.set_ylabel(f"savings at ε = {EPS}")
                if row_index == 1:
                    ax.set_xlabel("severity (0 = clean)")
        fig.tight_layout()
        handles = [Line2D([], [], color=METHOD_COLOR[method], marker="o", ms=4.2, mec="white") for method in methods]
        legend = fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                            bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=2.4)
        title_above_legend(fig, legend, f"Offline savings at ε = {EPS} under shift (max softmax score, mean over the "
                                        "15 CIFAR-C corruptions)")
        path = os.path.join(OUT_DIR, "fig1_savings_by_method.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def fig2_consistency_decomposition(results):
    """Salva la Figure 2. Le bar mostrano chi sbaglia quando l'early exit e l'exit 9 danno risposte diverse.
    La linea mostra l'accuracy dell'exit 9 su tutte le immagini, comprese quelle su cui i 2 exit concordano."""
    # Per il punto di partenza a severity 0 uso i risultati della calibration sul clean.
    recalibrated = results[results.method.isin(["clean", "recalibrated_threshold"])]
    summary = recalibrated.groupby(["dataset", "severity"])[["risk", "E1", "E2", "E3", "acc9"]].mean().reset_index()
    parts = [
        ("E1", "E1: early exit wrong, exit 9 right (harmful)", "#257de0"),
        ("E2", "E2: early exit right, exit 9 wrong", "#f47230"),
        ("E3", "E3: both wrong, different classes", "#00b894"),
    ]
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
        for ax, (dataset, title) in zip(axes, DATASET_TITLES.items()):
            group = summary[summary.dataset == dataset].sort_values("severity")
            severities = group.severity.to_numpy()
            # Ogni bar rappresenta tutti i disagreements. Divido le frequenze medie di E1, E2 ed E3 per il risk medio.
            # Così ogni disagreement ha lo stesso peso e le 3 quote sommano a 1.
            bottom = np.zeros(len(group))
            for column, _, color in parts:
                share = (group[column] / group.risk).to_numpy()
                ax.bar(severities, share, width=0.62, bottom=bottom, color=color,
                       edgecolor="white", linewidth=1.2, zorder=2)
                bottom += share
            # La parte blu misura quanto spesso l'exit 9 ha ragione nei disagreements. La linea usa tutti gli input.
            # Se il disagreement fosse indipendente dal fatto che l'exit 9 ha ragione, le 2 quote coinciderebbero.
            ax.plot(severities, group.acc9, color=TEXT, lw=1.3, zorder=3)
            ax.plot(severities, group.acc9, "o", color=TEXT, ms=4.2, mec="white", mew=1.0, zorder=4)
            # Il numero in blu è la harmful share.
            for severity_value, e1_share in zip(severities, group.E1 / group.risk):
                ax.text(severity_value, e1_share / 2, f"{e1_share:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            ax.set_xticks(severities, ["clean"] + [str(severity) for severity in severities[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
        axes[0].set_ylabel("share of the consistency risk")
        fig.subplots_adjust(wspace=0.08)
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in parts]
        handles.append(Line2D([], [], color=TEXT, lw=1.3, marker="o", ms=4.2, mec="white"))
        labels = [label for _, label, _ in parts] + [
            "accuracy of exit 9 (E1 share if disagreements were independent of it)"
        ]
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                            frameon=False, columnspacing=1.6)
        title_above_legend(fig, legend, "Consistency risk at the λ of recalibrated_threshold, split into E1 + E2 + E3")
        path = os.path.join(OUT_DIR, "fig2_consistency_decomposition.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def end_labels(ax, ends, min_gap):
    """Scrive i nomi delle curve a destra del plot. Usa le medie finali in ends per ordinarli
    e tiene le labels distanti almeno min_gap senza spostare le curve."""
    # Ogni voce di ends contiene la media sugli ultimi 10.000 input, il nome del metodo e il colore.
    # Ordino le labels dal basso verso l'alto usando la media finale, che oscilla meno dell'ultimo punto.
    ordered = sorted(ends)
    positions = [entry[0] for entry in ordered]
    # Se 2 labels sono troppo vicine, alzo quella sopra finché resta almeno min_gap dalla label sotto.
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    # Ora le labels possono essere troppo in alto. Le sposto tutte della stessa quantità per riportare
    # la loro altezza media a quella iniziale senza perdere la distanza minima.
    shift = np.mean([entry[0] for entry in ordered]) - np.mean(positions)
    # Per x uso la larghezza del panel come unità. A 1 sono sul bordo destro, oltre 1 sono nel margine.
    # Per y uso la scala dei savings, così i nomi restano vicini alle rispettive curve.
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color), y_pos in zip(ordered, positions):
        ax.plot([1.02, 1.08], [y_pos + shift] * 2, transform=transform, color=color, lw=1.6, clip_on=False)
        ax.text(1.095, y_pos + shift, name, transform=transform, ha="left", va="center", fontsize=7.2, color=TEXT,
                clip_on=False)


def coarse(values):
    """Rende la curva meno rumorosa. Prende i valori a gruppi di 5 e restituisce la media di ogni gruppo.
    Con 400 block da 100 input ottengo 80 punti da 500 input, senza usare lo stesso block 2 volte."""
    return values.reshape(-1, STEP // BLOCK).mean(axis=1)


def fig3_online_step_shift():
    """Legge online_curves.csv.gz e salva la Figure 3 per lo shift a severity 3.
    In alto confronto il risk dei 5 metodi, in basso i savings dopo aver pagato audit e fit."""
    curves = pd.read_csv("results/online_curves.csv.gz")
    methods = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware",
               "controller_maps_oracle"]
    # Uso distanze diverse tra i nomi perché la scala verticale dei savings cambia tra i 2 dataset.
    label_gap = {"cifar10": 0.022, "cifar100": 0.0127}
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.0), sharex=True)
        for col_index, (dataset, title) in enumerate(DATASET_TITLES.items()):
            for row_index, metric in enumerate(["risk", "net"]):
                ax = axes[row_index, col_index]
                # La linea verticale segna lo shift dopo 10.000 input. La fascia evidenzia gli ultimi 10.000.
                ax.axvspan(30, 40, color=WASH, zorder=0, lw=0)
                ax.axvline(10, color=AXIS, lw=0.8, zorder=1)
                ends = []
                for method in methods:
                    curve = curves[(curves.dataset == dataset) & (curves.method == method)].sort_values("start")
                    # Ogni punto è al centro di 500 input. Divido per 1.000 per esprimere il tempo in migliaia di input.
                    x_thousands = coarse(curve.start.to_numpy() + BLOCK / 2) / 1000
                    ax.plot(x_thousands, coarse(curve[metric].to_numpy()), color=METHOD_COLOR[method], zorder=2)
                    ends.append((curve[metric][curve.start >= 30000].mean(), method, METHOD_COLOR[method]))
                ax.set_xlim(0, 40)
                if row_index == 0:
                    # Le labels devono seguire il tempo sull'axis x e restare in alto anche se cambia la scala del risk.
                    # Per questo misuro x in migliaia di input e y come frazione dell'altezza del panel.
                    transform = blended_transform_factory(ax.transData, ax.transAxes)
                    ax.text(10.4, 0.985, "shift", transform=transform, ha="left", va="top", fontsize=7, color=TEXT2)
                    ax.text(30.4, 0.985, "last 10,000", transform=transform, ha="left", va="top", fontsize=6.8,
                            color=TEXT2)
                    # Il controller può superare il risk desiderato (linea tratteggiata), specie subito dopo lo shift.
                    ax.axhline(EPS, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                    ax.text(0.3, EPS, f"ε = {EPS}", ha="left", va="bottom", fontsize=7, color=TEXT2)
                    ax.set_ylim(0.02, 0.125)
                    ax.set_title(title, pad=4)
                    ax.set_ylabel("consistency risk")
                else:
                    end_labels(ax, ends, label_gap[dataset])
                    ax.set_ylabel("net savings")
                    ax.set_xlabel("inputs of the stream (thousands)")
        fig.subplots_adjust(top=0.87, wspace=1.05, hspace=0.14)
        handles = [Line2D([], [], color=METHOD_COLOR[method], lw=1.6) for method in methods]
        legend = fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                            bbox_to_anchor=(0.5, 0.915), ncol=2, frameon=False, handlelength=2.6, columnspacing=1.6)
        title_above_legend(fig, legend, "Online stream at severity 3: 10,000 clean inputs, then 30,000 shifted "
                                        "(mean over networks and corruptions)")
        path = os.path.join(OUT_DIR, "fig3_online_step_shift.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def main():
    """Legge le tabelle dei risultati offline e online e salva le 3 figure PNG in docs/figures/."""
    os.makedirs(OUT_DIR, exist_ok=True)
    results = pd.read_csv("results/offline.csv.gz")
    fig1_offline_savings(results)
    fig2_consistency_decomposition(results)
    fig3_online_step_shift()


if __name__ == "__main__":
    main()
