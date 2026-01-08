import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Projection into 2D
theta = 30.0 / 360.0 * 2.0 * np.pi
proj = np.array([
    [-np.cos(theta),  np.cos(theta), 0.0],
    [-np.sin(theta), -np.sin(theta), 1.0],
], dtype=float)

w = 0.995

# Important lines
ts = np.linspace(0, 1, 10000)
PBd1 = proj @ np.array([ts, 1 - ts, 0 * ts])
PBd2 = proj @ np.array([0 * ts, ts, 1 - ts])
PBd3 = proj @ np.array([ts, 0 * ts, 1 - ts])

null1 = proj @ np.array([
    1 - ts - (2 - w - ts) / (3 * w),
    ts,
    (2 - w - ts) / (3 * w),
])

null2 = proj @ np.array([
    1 - ts - (3 * ts - ts**2 - 2) / (3 * ts - 4 * w),
    ts,
    (3 * ts - ts**2 - 2) / (3 * ts - 4 * w),
])


# ODE to solve
def f(t, v):
    x, y, z = v
    Px = 3 * (1 - y)
    Py = 5 * (1 - y) + y - 4 * w * z
    Pz = 3 * (1 - y) + w * y
    Pbar = 3 - y - y**2 - 3 * w * y * z
    return [
        x * (Px - Pbar),
        y * (Py - Pbar),
        z * (Pz - Pbar),
    ]


# Initial conditions for specific initail TFT proportions
n_edge = 8
eps_edge = 1e-11
initial_conditions = []
for s in np.linspace(0.58, 0.95, n_edge):
    v = np.array([s, eps_edge, 1 - s], dtype=float)
    v /= v.sum()
    initial_conditions.append(v)

t_span = (0.0, 100.0)
t_eval = np.linspace(*t_span, 100000)


# Plot function for different initial TFT amounts
def draw_plot(ax, z0, title):
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.8, 1.2)
    ax.axis("off")
    ax.set_title(title, fontsize=14)

    # The simplex
    ax.plot(PBd1[0], PBd1[1], "-", color="black", linewidth=1.5)
    ax.plot(PBd2[0], PBd2[1], "-", color="black", linewidth=1.5)
    ax.plot(PBd3[0], PBd3[1], "-", color="black", linewidth=1.5)

    # Labels to stratgies
    ax.text(-0.8660254 - 0.22, -0.5 - 0.05, r"AllC", fontsize=13)
    ax.text( 0.8660254 + 0.05, -0.5 - 0.05, r"AllD", fontsize=13)
    ax.text(-0.072, 1.05, r"TFT", fontsize=13)

    # The nullcines
    ax.plot(null1[0], null1[1], linestyle="--", linewidth=2.5, color="red")
    ax.plot(null2[0], null2[1], linestyle="--", linewidth=2.5, color="red")

    # Labels to nullclines
    ax.text(-0.9, 0.30, r"$z = \frac{(y-2)(y-1)}{w(4-3y)}$", fontsize=12, color="red")
    ax.text(-0.95, 0.03, r"$z = \frac{2-y-w}{3w}$", fontsize=12, color="red")

    # Trajectories with end points
    for v0 in initial_conditions:
        sol = solve_ivp(f, t_span, v0, t_eval=t_eval, method="RK45")
        orbittriangle = proj @ sol.y
        v_end = sol.y[:, -1]
        end = proj @ v_end

        ax.plot(orbittriangle[0], orbittriangle[1], linewidth=1.5, color="black")
        ax.plot(end[0], end[1], marker=".", linestyle="None", markersize=10, color="black")

    # Special low TFT trajectory in blue
    v0_special = np.array([1 - eps_edge - z0, eps_edge, z0], dtype=float)
    sol = solve_ivp(f, t_span, v0_special, t_eval=t_eval, method="RK45")
    orbittriangle = proj @ sol.y
    v_end = sol.y[:, -1]
    end1 = proj @ v_end

    ax.plot(orbittriangle[0], orbittriangle[1], linewidth=3.0, color="blue")
    ax.plot(end1[0], end1[1], marker=".", linestyle="None", markersize=10, color="blue")


# Running the plots
if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    fig.patch.set_alpha(0.0)

    draw_plot(axes[0], z0=0.01, title="1% TFT")
    draw_plot(axes[1], z0=0.02, title="2% TFT")

    plt.tight_layout()

    fig.savefig("Plots/1pct_vs_2pct_TFT_side_by_side.pdf", bbox_inches="tight")

    plt.show()
