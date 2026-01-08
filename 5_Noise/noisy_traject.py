import numpy as np
import matplotlib.pyplot as plt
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


def make_initial_conditions_on_TFT_AllC_edge(n_points=20, eps_edge=0.01):
    # Points on AllC-TFT but we move them in by eps_edge
    s_vals = np.linspace(0.0, 1.0, n_points + 2)[1:-1]
    ics = []
    for s in s_vals:
        x = np.array([1.0 - s, 0.0, s], dtype=float)
        x = np.array([x[0] * (1 - eps_edge), eps_edge, x[2] * (1 - eps_edge)], dtype=float)
        x /= x.sum()
        ics.append(x)
    return ics


# Plotting
if __name__ == "__main__":
    R, S, T, P = 3, 0, 5, 1
    k, eps, w = 1, 1e-3, 0.995

    A = abar_matrices(R, S, T, P, k, eps, w)
    f = replicator_rhs(A)

    initial_conditions = make_initial_conditions_on_TFT_AllC_edge(n_points=20, eps_edge=0.01)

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

    # Trajectories from edges
    t_span = (0.0, 100.0)
    t_eval = np.linspace(*t_span, 20000)
    for v0 in initial_conditions:
        sol = solve_ivp(f, t_span, v0, t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-12)
        orbittriangle = proj @ sol.y
        plt.plot(orbittriangle[0], orbittriangle[1], linewidth=2.5, color="black")

    # Special long run endpoint in blue to see the attractor
    v0 = np.array([0.43514, 0.08212, 0.48274])
    sol = solve_ivp(f, (0.0, 20000.0), v0, t_eval=np.linspace(0.0, 20000.0, 40000),
                    method="RK45", rtol=1e-9, atol=1e-12)
    x_star = sol.y[:, -1]
    end = proj @ x_star

    plt.plot(end[0], end[1], marker=".", linestyle="None", markersize=16, color="blue")

    plt.text(-1.0, 0.37, rf"$\mathbf{{x}}^*_1 = {x_star[0]:.3f}$", fontsize=15, color="blue")
    plt.text(-1.0, 0.25, rf"$\mathbf{{x}}^*_2 = {x_star[1]:.3f}$", fontsize=15, color="blue")
    plt.text(-1.0, 0.13, rf"$\mathbf{{x}}^*_3 = {x_star[2]:.3f}$", fontsize=15, color="blue")

    plt.savefig("Plots/noisy_lines.pdf", bbox_inches="tight")
    plt.show()
