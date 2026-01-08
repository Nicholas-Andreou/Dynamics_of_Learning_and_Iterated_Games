import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Setting up the payoffs for each interaction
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


# The Markov part for GTFT vs GTFT, where g is generosity level
def gtft_gtft_transition_matrix(eps, k, g):
    ke = k * eps

    p = 1.0 - eps
    q = g * (1.0 - eps) + (1.0 - g) * ke

    return np.array(
        [
            [p * p, p * (1 - p), (1 - p) * p, (1 - p) * (1 - p)],
            [q * p, q * (1 - p), (1 - q) * p, (1 - q) * (1 - p)],
            [p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q)],
            [q * q, q * (1 - q), (1 - q) * q, (1 - q) * (1 - q)],
        ],
        dtype=float,
    )


# Using Neumann series again
def a_bar_gtft_gtft_exact(R, S, T, P, eps, k, g, w):
    M = gtft_gtft_transition_matrix(eps, k, g)
    v1 = np.array([(1 - eps) ** 2, eps * (1 - eps), eps * (1 - eps), eps**2], dtype=float)
    s = np.array([R, S, T, P], dtype=float)

    x = np.linalg.solve(np.eye(4) - w * M, s)
    return (1 - w) * float(v1 @ x)


def abar_matrices(R, S, T, P, k, eps, w, g):
    R_til, S_til, T_til, P_til = a_values(R, S, T, P, eps, k)
    ke = k * eps

    Abar = np.zeros((3, 3), dtype=float)

    d_after_c = eps * (1 - g)
    d_after_d = (1 - ke) * (1 - g)

    # Row 1 for AllC
    Abar[0, 0] = R_til
    Abar[0, 1] = S_til
    Abar[0, 2] = (1 - w) * R_til + w * ((1 - d_after_c) * R_til + d_after_c * S_til)

    # Row 2 for AllD
    Abar[1, 0] = T_til
    Abar[1, 1] = P_til
    Abar[1, 2] = (1 - w) * T_til + w * ((1 - d_after_d) * T_til + d_after_d * P_til)

    # Row 3 for GTFT
    Abar[2, 0] = (1 - w) * R_til + w * ((1 - d_after_c) * R_til + d_after_c * T_til)
    Abar[2, 1] = (1 - w) * S_til + w * ((1 - d_after_d) * S_til + d_after_d * P_til)

    # Adding the GTFT vs GTFT interactions
    a33_exact = a_bar_gtft_gtft_exact(R, S, T, P, eps, k, g, w)
    Abar_exact = Abar.copy()
    Abar_exact[2, 2] = a33_exact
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


def make_initial_conditions_on_GTFT_AllC_edge(eps_edge=1e-11):
    # Points on AllC-GTFT but we move them in by eps_edge
    # Here we force the key points of 0.51 and 0.49
    forced = np.array([0.5 - 1e-2, 0.5 + 1e-2], dtype=float)
    ics = []
    for s in forced:
        x = np.array([1.0 - s, 0.0, s], dtype=float)
        x = np.array([x[0] * (1 - eps_edge), eps_edge, x[2] * (1 - eps_edge)], dtype=float)
        x /= x.sum()
        ics.append(x)
    return ics


def plot_for_g(ax, R, S, T, P, k, eps, w, g):
    A = abar_matrices(R, S, T, P, k, eps, w, g)

    f = replicator_rhs(A)
    initial_conditions = make_initial_conditions_on_GTFT_AllC_edge(eps_edge=1e-15)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.8, 1.2)
    ax.axis("off")
    ax.set_title(rf"$g={g:.5f}$", fontsize=14)

    # Boundary
    ax.plot(PBd1[0], PBd1[1], "-", linewidth=1.5, color="black")
    ax.plot(PBd2[0], PBd2[1], "-", linewidth=1.5, color="black")
    ax.plot(PBd3[0], PBd3[1], "-", linewidth=1.5, color="black")

    # Labels for AllC, AllD, GTFT
    ax.text(-0.8660254 - 0.22, -0.5 - 0.05, r"AllC", fontsize=15)
    ax.text(0.8660254 + 0.05, -0.5 - 0.05, r"AllD", fontsize=15)
    ax.text(-0.10, 1.05, r"GTFT", fontsize=15)

    # Red and blue trajectories for the forced initial conditions
    t_span = (0.0, 100.0)
    t_eval = np.linspace(*t_span, 20000)

    # 50% GTFT line
    ts_half = np.linspace(0.0, 0.5, 2000)
    PB_z05 = proj @ np.vstack([ts_half, 0.5 - ts_half, 0.5 * np.ones_like(ts_half)])
    ax.plot(PB_z05[0], PB_z05[1], linewidth=2, color="black")
    ax.text(-0.67, 0.25, r"$z = \frac{1}{2}$", fontsize=15)

    red_v0 = initial_conditions[0]
    red_sol = solve_ivp(
            f, t_span, red_v0, t_eval=t_eval, method="RK45",
            rtol=1e-9, atol=1e-12
        )
    red_orbit = proj @ red_sol.y
    ax.plot(red_orbit[0], red_orbit[1], linewidth=3.5, color="firebrick")

    blue_v0 = initial_conditions[1]
    blue_sol = solve_ivp(
            f, t_span, blue_v0, t_eval=t_eval, method="RK45",
            rtol=1e-9, atol=1e-12
        )
    blue_orbit = proj @ blue_sol.y
    ax.plot(blue_orbit[0], blue_orbit[1], linewidth=3.5, color="blue")


# Plotting
if __name__ == "__main__":
    R, S, T, P = 3, 0, 5, 1
    k, eps, w = 1, 1e-3, 0.995

    g0 = 1.0 / 3.0
    gs = [g0 - 0.005, g0, g0 + 0.005]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, g in zip(axes, gs):
        plot_for_g(ax, R, S, T, P, k, eps, w, g)

    plt.tight_layout()
    plt.savefig("Plots/GTFT.pdf", bbox_inches="tight")
    plt.show()
