import axelrod as axl
from axelrod.strategies.memoryone import MemoryOnePlayer
import matplotlib.pyplot as plt
import numpy as np
import csv

C, D = axl.Action.C, axl.Action.D


# Function for building memory-one strategies
def m1(name, four_vector, initial=C):
    p = MemoryOnePlayer(four_vector=four_vector, initial=initial)
    p.name = name
    return p


def run_tournament_ranked(players, mean_csv_path="mean_scores.csv",
                          tft_vs_csv_path="tft_vs_opponents.csv", turns=200,
                          repetitions=50, noise=0.0, cmap="coolwarm"):

    tournament = axl.Tournament(players, turns=turns, repetitions=repetitions, noise=noise)
    results = tournament.play()

    # Payoff matric as a numpy array
    pm = np.asarray(results.payoff_matrix, dtype=float)

    # Finding the rankings based on the means (not median as default in axl)
    row_means = pm.mean(axis=1)
    order = np.argsort(-row_means)

    names_orig = [p.name for p in players]

    # Creating mean score csv to 4 s.f.
    with open(mean_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Rank_by_mean", "Name", "Mean_score"])
        for rank, idx in enumerate(order, start=1):
            idx = int(idx)
            w.writerow([rank, names_orig[idx], f"{row_means[idx]:.4g}"])

    # Ordering the payoff matrix for the rankings
    plot = axl.Plot(results)
    data_ranked = plot._payoff_dataset
    ordering = results.ranking
    pm_ranked = pm[np.ix_(ordering, ordering)]

    # Finding TFT's score for new csv
    names_ranked = [players[i].name for i in ordering]
    tft_pos = names_ranked.index("Tit For Tat")
    tft_row = pm_ranked[tft_pos, :]
    tft_col = pm_ranked[:, tft_pos]

    # Creating csv for TFT's avergae score to 4 s.f.
    with open(tft_vs_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Opponent", "TFT_score", "Opponent_score"])
        for j, opp_name in enumerate(names_ranked):
            w.writerow([opp_name, f"{tft_row[j]:.4g}", f"{tft_col[j]:.4g}"])

    fig = plot._payoff_heatmap(data_ranked, names_ranked, title="Payoff (ranked order)", cmap=cmap)
    ax = fig.axes[0]

    # Formatting heatmap
    n = len(names_ranked)
    ticks = list(range(0, n))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([names_ranked[i] for i in ticks], rotation=90, fontsize=7, ha="center")
    ax.set_yticklabels([names_ranked[i] for i in ticks], fontsize=7)

    fig.set_size_inches(10, 8)
    fig.tight_layout()

    return results, tft_row, tft_col


# Buidling the players
players = [s() for s in axl.axelrod_first_strategies]

# Type I Semi-reactive
Miser = m1("Miser", [1/2, 0, 1/4, 0], initial=C)
Temp_GTFT = m1("Temp.GTFT", [1, 1/2, 3/4, 1/2], initial=C)
Mid_Extort_T1 = m1("Mid.Extort.T1", [3/4, 0, 5/8, 0], initial=C)
Mid_Comply_T1 = m1("Mid.Comply.T1", [1, 1/4, 7/8, 1/4], initial=C)
Mid_Equal_T1 = m1("Mid.Equal.T1", [3/4, 1/4, 1/2, 1/4], initial=C)

# Type II Semi-reactive
Wary_GTFT = m1("Wary.GTFT", [1, 1/3, 1, 2/3], initial=C)
Mid_Comply_T2 = m1("Mid.Comply.T2", [1, 1/6, 1, 1/3], initial=C)
Mid_Equal_T2 = m1("Mid.Equal.T2", [2/3, 0, 2/3, 1/3], initial=C)

players += [Temp_GTFT, Miser, Mid_Equal_T1, Mid_Extort_T1, Mid_Comply_T1]
players += [Wary_GTFT, Mid_Comply_T2, Mid_Equal_T2]

# Running the sims
results, tft_row, tft_col = run_tournament_ranked(
    players, turns=200, repetitions=50, noise=0.0, cmap="coolwarm",
    mean_csv_path="mean_scores.csv"
)
plt.savefig("Plots/Heat_map.pdf", bbox_inches="tight")
plt.show()
