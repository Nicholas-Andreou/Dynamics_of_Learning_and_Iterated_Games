import numpy as np
import matplotlib.pyplot as plt

# Corner points
ST = np.array([0.2, 1.2])
PP = np.array([0.4, 0.4])
RR = np.array([0.8, 0.8])
TS = np.array([1.2, 0.2])


# The sx and sy key for the axes
def axes_key(ax):
    # axes arrows
    x0, y0 = 0.0, 0.0
    x_end, y_end = 0.22, 0.22
    ax.annotate("", xy=(x0 + x_end, y0), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=2), annotation_clip=False)
    ax.text(x0 + x_end - 0.15, y0 - 0.02, r"$s_X$", fontsize=16, va="top")
    ax.annotate("", xy=(x0, y0 + y_end), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=2), annotation_clip=False)
    ax.text(x0 - 0.02, y0 + y_end - 0.15, r"$s_Y$", fontsize=16,
            rotation=90, ha="right", va="bottom")

    # Fixing visuals
    ax.set_xlim(0.0, 1.5)
    ax.set_ylim(0.0, 1.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# Draws the line segments
def common_skeleton(ax, blue_edge):
    # edge colours
    col_ST_PP = "blue" if blue_edge == "B" else "k"
    col_RR_TS = "blue" if blue_edge == "A" else "k"

    ax.plot([ST[0], PP[0]], [ST[1], PP[1]], color=col_ST_PP, lw=3, solid_capstyle="round")
    ax.plot([PP[0], TS[0]], [PP[1], TS[1]], color="black", lw=3, solid_capstyle="round")
    ax.plot([ST[0], RR[0]], [ST[1], RR[1]], color="black", lw=3, solid_capstyle="round")
    ax.plot([RR[0], TS[0]], [RR[1], TS[1]], color=col_RR_TS, lw=3, solid_capstyle="round")

    # The corner payoffs
    ax.scatter([ST[0], PP[0], RR[0], TS[0]],
               [ST[1], PP[1], RR[1], TS[1]],
               s=50, color="black", zorder=5)

    # The corner labels
    ax.text(ST[0] - 0.03, ST[1] + 0.08, r"$(S,T)$", fontsize=18)
    ax.text(PP[0] - 0.08, PP[1] - 0.15, r"$(P,P)$", fontsize=18)
    ax.text(RR[0] + 0.03, RR[1] + 0.02, r"$(R,R)$", fontsize=18, zorder=7)
    ax.text(TS[0] - 0.02, TS[1] - 0.18, r"$(T,S)$", fontsize=18)


# Draws the special payoff line in red
def dashed_line(ax, anchor, pt, label):
    gradient = pt - anchor
    a = anchor - 0.9 * gradient
    b = anchor + 1.8 * gradient

    ax.plot([a[0], b[0]], [a[1], b[1]],
            color="firebrick", lw=3, linestyle=(0, (4, 4)), zorder=3)

    # Labelling the line
    m = 0.5 * (a + b)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    ax.text(m[0] + 0.1 * n[0], m[1] + 0.1 * n[1],
            label, color="firebrick", fontsize=18,
            ha="center", va="center")


# Draws the blue ZD region with the intersection point
def draw_zd(ax, mode="extort", R=3, S=0, T=5, P=1, frac_on_A=0.3, frac_on_B=0.3):

    if mode == "extort":
        common_skeleton(ax, blue_edge="A")

        # Pick point on A
        pt = (1 - frac_on_A) * RR + frac_on_A * TS
        ax.scatter([pt[0]], [pt[1]], s=50, color="firebrick", zorder=6)

        dashed_line(ax, anchor=PP, pt=pt, label=r"$\ell_\chi$")

        # Label A
        midA = 0.4 * RR + 0.6 * TS
        ax.text(midA[0] + 0.05, midA[1] - 0.02, r"$A$", color="blue", fontsize=22)

    elif mode == "complier":
        common_skeleton(ax, blue_edge="B")

        # Pick point on B
        pt = (1 - frac_on_B) * PP + frac_on_A * ST
        ax.scatter([pt[0]], [pt[1]], s=50, color="firebrick", zorder=6)

        dashed_line(ax, anchor=RR, pt=pt, label=r"$\ell_{\kappa}$")

        # Label B
        midB = 0.4 * PP + 0.6 * ST
        ax.text(midB[0] - 0.15, midB[1] + 0.02, r"$B$", color="blue", fontsize=22)

    axes_key(ax)


if __name__ == "__main__":
    R, S, T, P = 3, 0, 5, 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    draw_zd(axes[0], mode="extort",   R=R, S=S, T=T, P=P, frac_on_A=0.30)
    draw_zd(axes[1], mode="complier", R=R, S=S, T=T, P=P, frac_on_B=0.3)

    plt.tight_layout()
    fig.savefig("Plots/extort_vs_complier_side_by_side.pdf", bbox_inches="tight")
    plt.show()
