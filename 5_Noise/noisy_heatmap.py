import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib as mpl
from scipy.integrate import solve_ivp


# Setting up the payoffs for each intention
def a_values(R, S, T, P, eps, k):
    ke = k * eps

    R_til = R * (1 - eps) ** 2 + (S + T) * eps * (1 - eps) + P * eps**2
    S_til = (
        R * (1 - eps) * ke
        + S * (1 - eps) * (1 - ke)
        + T * eps * ke
        + P * eps * (1 - ke)
    )
    T_til = (
        R * ke * (1 - eps)
        + S * ke * eps
        + T * (1 - ke) * (1 - eps)
        + P * (1 - ke) * eps
    )
    P_til = R * ke**2 + (S + T) * ke * (1 - ke) + P * (1 - ke) ** 2
    return R_til, S_til, T_til, P_til


# The Markov part for TFT vs TFT
def tft_tft_transition_matrix(eps, k):
    ke = k * eps

    return np.array(
        [
            [(1 - eps) ** 2, eps * (1 - eps), eps * (1 - eps), eps**2],
            [ke * (1 - eps), ke * eps, (1 - eps) * (1 - ke), eps * (1 - ke)],
            [ke * (1 - eps), (1 - eps) * (1 - ke), ke * eps, eps * (1 - ke)],
            [ke**2, ke * (1 - ke), ke * (1 - ke), (1 - ke) ** 2],
        ],
        dtype=float,
    )


# Using the Neumann series to get TFT interaction exactly
def a_bar_tft_tft_exact(R, S, T, P, eps, k, w):
    M = tft_tft_transition_matrix(eps, k)
    v1 = np.array([(1 - eps) ** 2, eps * (1 - eps), eps * (1 - eps), eps**2], dtype=float)
    s = np.array([R, S, T, P], dtype=float)
    x = np.linalg.solve(np.eye(4) - w * M, s)
    return (1 - w) * float(v1 @ x)


# Using the round-average matrix
def abar_matrices(R, S, T, P, k, eps, w):
    R_til, S_til, T_til, P_til = a_values(R, S, T, P, eps, k)
    ke = k * eps

    Abar = np.zeros((3, 3), dtype=float)

    # Row 1 for AllC
    Abar[0, 0] = R_til
    Abar[0, 1] = S_til
    Abar[0, 2] = (1 - w) * R_til + w * ((1 - eps) * R_til + eps * S_til)

    # Row 2 for AllD
    Abar[1, 0] = T_til
    Abar[1, 1] = P_til
    Abar[1, 2] = (1 - w) * T_til + w * (ke * T_til + (1 - ke) * P_til)

    # Row 3 for TFT
    Abar[2, 0] = (1 - w) * R_til + w * ((1 - eps) * R_til + eps * T_til)
    Abar[2, 1] = (1 - w) * S_til + w * (ke * S_til + (1 - ke) * P_til)

    # Filling in the TFT vs TFT part
    Abar_exact = Abar.copy()
    Abar_exact[2, 2] = a_bar_tft_tft_exact(R, S, T, P, eps, k, w)

    return Abar_exact


# Using replicator dynamics based off of the lecture notes
theta = 30.0 / 360.0 * 2.0 * np.pi
proj = np.array([
    [-np.cos(theta),  np.cos(theta), 0.0],
    [-np.sin(theta), -np.sin(theta), 1.0]
])

ts = np.linspace(0, 1, 6000)
PBd1 = proj @ np.array([ts, 1 - ts, 0 * ts])
PBd2 = proj @ np.array([0 * ts, ts, 1 - ts])
PBd3 = proj @ np.array([ts, 0 * ts, 1 - ts])


def replicator_rhs(A):
    def f(t, x):
        Ax = A @ x
        xAx = float(x @ Ax)
        return x * (Ax - xAx)
    return f


# Plotting only for one initial condition
if __name__ == "__main__":
    R, S, T, P = 3, 0, 5, 1
    k, eps, w = 1, 1e-3, 0.995

    A = abar_matrices(R, S, T, P, k, eps, w)
    f = replicator_rhs(A)
    t_span = (0.0, 30000.0)
    t_eval = np.linspace(*t_span, 40000)

    # The plotting
    plt.figure(figsize=(6, 6))
    plt.box(False)
    plt.axis(False)

    ax = plt.gca()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.8, 1.2)

    # Labels and simplex
    plt.text(-0.8660254 - 0.22, -0.5 - 0.05, r"AllC", fontsize=15)
    plt.text( 0.8660254 + 0.05, -0.5 - 0.05, r"AllD", fontsize=15)
    plt.text(-0.072, 1.05, r"TFT", fontsize=15)

    plt.plot(PBd1[0], PBd1[1], "-", color="black", linewidth=1.5)
    plt.plot(PBd2[0], PBd2[1], "-", color="black", linewidth=1.5)
    plt.plot(PBd3[0], PBd3[1], "-", color="black", linewidth=1.5)

    # New variable for the initial distance from the AllC-TFT edge
    delta = 1e-5
    v0 = np.array([1 - delta - 0.01, delta, 0.01])
    sol = solve_ivp(
        f, t_span, v0, t_eval=t_eval, method="RK45",
        rtol=1e-9, atol=1e-12
    )

    orbittriangle = proj @ sol.y
    x = orbittriangle[0]
    y = orbittriangle[1]
    t = sol.t

    # Build line segments for the heat map
    points = np.column_stack([x, y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    # Colour map by time
    norm = mpl.colors.Normalize(vmin=t.min(), vmax=t.max())
    lc = LineCollection(segments, cmap="viridis", norm=norm)
    lc.set_array(t[:-1])
    lc.set_linewidth(2.5)

    ax = plt.gca()
    ax.add_collection(lc)

    plt.savefig("Plots/noisyheat.pdf", bbox_inches="tight")
    plt.show()
