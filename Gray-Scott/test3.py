import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ----------------------------------------------------------------------------
# Parameters for the Gray–Scott reaction–diffusion system
# ----------------------------------------------------------------------------
Du = 0.16           # Diffusion rate of chemical U
Dv = 0.08           # Diffusion rate of chemical V
F  = 0.06           # Feed rate of U
k  = 0.0606         # Kill rate of V

# ----------------------------------------------------------------------------
# Grid and spatial setup
# ----------------------------------------------------------------------------
grid_size = 200
x = np.linspace(-1, 1, grid_size)
y = np.linspace(-1, 1, grid_size)
X, Y = np.meshgrid(x, y)

# ----------------------------------------------------------------------------
# Time settings
# ----------------------------------------------------------------------------
dt = 1.0
total_steps = 30000
steps_per_frame = 50

# ----------------------------------------------------------------------------
# Shear flow (advection) parameters
# ----------------------------------------------------------------------------
gamma_dot = 2
dt_step = 0.02
startflow = 0
endflow = 800

# ----------------------------------------------------------------------------
# Global counter for frame calls (won't reset)
# ----------------------------------------------------------------------------
record = 0

# ----------------------------------------------------------------------------
# Laplacian operator with periodic boundary conditions
# ----------------------------------------------------------------------------
def laplacian(Z):
    i = np.arange(grid_size)
    j = np.arange(grid_size)
    i_up    = (i - 1) % grid_size
    i_down  = (i + 1) % grid_size
    j_left  = (j - 1) % grid_size
    j_right = (j + 1) % grid_size

    return (
        Z[i_up][:, j] + Z[i_down][:, j]
      + Z[i][:, j_left] + Z[i][:, j_right]
      - 4 * Z
    )

# ----------------------------------------------------------------------------
# Initial conditions
# ----------------------------------------------------------------------------
def init_conditions(size, stripe_freq=6, noise_amp=0.02):
    U = np.ones((size, size))
    x_lin = np.linspace(0, 2 * np.pi, size)
    X_tile = np.tile(x_lin, (size, 1))
    V = 0.25 * (1 + 0.5 * np.sin(stripe_freq * X_tile))
    V += noise_amp * (np.random.rand(size, size) - 0.5)
    return U, V

# Generate initial U, V
U, V = init_conditions(grid_size)

# ----------------------------------------------------------------------------
# Set up the matplotlib figure and axes for animation
# ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
caxU = ax1.imshow(U, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax1.set_title('U concentration')
ax1.axis('off')
caxV = ax2.imshow(V, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax2.set_title('V concentration')
ax2.axis('off')

# ----------------------------------------------------------------------------
# Shear flow (advection) function
# ----------------------------------------------------------------------------
def flow(Z, frame):
    shift_phys = gamma_dot * Y[:, 0] * dt_step
    shift_pix = shift_phys * (grid_size - 1) / 2
    Z_new = np.empty_like(Z)
    for j in range(grid_size):
        row = Z[j]
        s = shift_pix[j]
        i_int = int(np.floor(s))
        frac = s - i_int
        row_int = np.roll(row, -i_int)
        row_next = np.roll(row_int, -1)
        Z_new[j] = (1 - frac) * row_int + frac * row_next
    return Z_new

# ----------------------------------------------------------------------------
# Animation update function
# ----------------------------------------------------------------------------
def update(frame):
    global U, V, record
    record += 1

    for _ in range(steps_per_frame):
        Lu  = laplacian(U)
        Lv  = laplacian(V)
        UV2 = U * V * V
        U += (Du * Lu - UV2 + F * (1 - U)) * dt
        V += (Dv * Lv + UV2 - (F + k) * V) * dt
        np.clip(U, 0, 1, out=U)
        np.clip(V, 0, 1, out=V)

    if frame * steps_per_frame > startflow and frame * steps_per_frame < endflow:
        U = flow(U, frame)
        V = flow(V, frame)

    caxU.set_data(U)
    caxV.set_data(V)
    fig.suptitle(f"Step {frame * steps_per_frame} | Record {record}")
    return caxU, caxV

# ----------------------------------------------------------------------------
# Run the animation
# ----------------------------------------------------------------------------
frames = total_steps // steps_per_frame
anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False, repeat=False)
plt.show()

# ----------------------------------------------------------------------------
# Save as GIF
# ----------------------------------------------------------------------------
writer = PillowWriter(fps=20, loop=0)
anim.save('gray_scott_shear2.gif', writer=writer, dpi=150)

# ----------------------------------------------------------------------------
# Show final figure
# ----------------------------------------------------------------------------
plt.show()
