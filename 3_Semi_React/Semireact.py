import numpy as np
import matplotlib.pyplot as plt


# Labelling all the key points of interest
def label_points_3d(ax, pts, labels, offset=(0.02, 0.02, 0.02), fontsize=10):
    pts = np.asarray(pts)
    dx, dy, dz = offset
    for (x, y, z), lab in zip(pts, labels):
        ax.text(x + dx, y + dy, z + dz, lab, fontsize=fontsize)


# Red plot: (p_R, p_S = p_P, p_T)
fig1 = plt.figure()
ax1 = fig1.add_subplot(111, projection="3d")
ax1.view_init(elev=12, azim=-45)

# Key points to show
key_red = np.array([
    [1.0, 1.0, 1.0],   # AllC
    [0.0, 0.0, 0.0],   # AllD
    [1.0, 0.0, 1.0],   # TFT
    [0.5, 0.0, 0.25],  # Miser
    [1.0, 0.5, 0.75],  # Tempted-GTFT
])
ax1.scatter(key_red[:, 0], key_red[:, 1], key_red[:, 2], s=80)

# Labelling the key strategies
labels_red = [
    r"AllC  $(1,1,1,1)$",
    r"AllD  $(0,0,0,0)$",
    r"TFT  $(1,0,1,0)$",
    r"Miser  $(\frac{1}{2},0,\frac{1}{4}, 0)$",
    r"Tempted-GTFT  $(1,\frac{1}{2},\frac{3}{4}, \frac{1}{2})$",
]
label_points_3d(ax1, key_red, labels_red, offset=(0.02, 0.02, 0.02), fontsize=11)

# Line segment
t = np.linspace(0.5, 1.0, 400)
ax1.plot(t, t - 0.5, t - 0.25, linewidth=2)

# Curve 1
t = np.linspace(1.0, 1e4, 1500)
ax1.plot((3 + 2*t) / (1 + 4*t), np.zeros_like(t), (4 + t) / (1 + 4*t), linewidth=2)

# Curve 2
t = np.linspace(1.0, 1e4, 1500)
ax1.plot(np.ones_like(t), 1 - (3/(1 + 4*t)) * (1 + (2/3)*t), (3/(1 + 4*t)) * (t + 2/3), linewidth=2)

# Title and axes (doesn't like mathcal)
ax1.set_title("Specialist ZDs in $\mathcal{D}_X$")
ax1.set_xlabel(r"$p_R$")
ax1.set_ylabel(r"$p_S = p_P$")
ax1.set_zlabel(r"$p_T$")
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.set_zlim(0, 1)
ax1.set_box_aspect((1, 1, 1))
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_zticks([])

# Plot it all red
for line in ax1.lines:
    line.set_color("red")
for coll in ax1.collections:
    coll.set_color("red")
fig1.set_size_inches(5.6, 4.8)
fig1.subplots_adjust(left=-0.2, right=0.99, bottom=0.002, top=0.95)
fig1.savefig("Plots/react_D.pdf")


# Purple plot: (p_R = p_T, p_S, p_P)
fig2 = plt.figure()
ax2 = fig2.add_subplot(111, projection="3d")
ax2.view_init(elev=12, azim=-45)

# Key points to show
key_purp = np.array([
    [1.0, 1.0, 1.0],     # AllC
    [0.0, 0.0, 0.0],     # AllD
    [1.0, 0.0, 0.0],     # TFT (since p_P=0 here)
    [1.0, 1/3, 2/3],     # Wary-GTFT (projected)
])
ax2.scatter(key_purp[:, 0], key_purp[:, 1], key_purp[:, 2], s=80)

# Labels for the key points
labels_purp = [
    r"AllC  $(1,1,1,1)$",
    r"AllD  $(0,0,0,0)$",
    r"TFT  $(1,0,1,0)$",
    r"Wary-GTFT  $(1,\frac{1}{3},1,\frac{2}{3})$",
]
label_points_3d(ax2, key_purp, labels_purp, offset=(0.02, 0.02, 0.02), fontsize=11)

# Line segment
t = np.linspace(1/3, 2/3, 400)
ax2.plot(1/3 + t, t - 1/3, t, linewidth=2)

# Curve
t = np.linspace(1.0, 1e4, 1500)
ax2.plot(np.ones_like(t), (t - 1) / (2 + 3*t), (2*t - 2) / (2 + 3*t), linewidth=2)

# Title and axes (doesn't like mathcal)
ax2.set_title("Specialist ZDs in $\mathcal{C}_X$")
ax2.set_xlabel(r"$p_R = p_T$")
ax2.set_ylabel(r"$p_S$")
ax2.set_zlabel(r"$p_P$")
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.set_zlim(0, 1)
ax2.set_box_aspect((1, 1, 1))
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_zticks([])

# Make it all purple
for line in ax2.lines:
    line.set_color("purple")
for coll in ax2.collections:
    coll.set_color("purple")
fig2.set_size_inches(5.6, 4.8)
fig2.subplots_adjust(left=-0.2, right=0.99, bottom=0.002, top=0.95)
fig2.savefig("Plots/react_C.pdf")
plt.show()
