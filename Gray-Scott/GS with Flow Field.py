import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ----------------------------------------------------------------------------
# 参数设置
# ----------------------------------------------------------------------------
Du = 0.16           # Diffusion rate of chemical U #0.16
Dv = 0.08            # Diffusion rate of chemical V #0.08
F  = 0.06           # Feed rate of U                    # 0.060
k  = 0.0606           # Kill rate (removal) of V          # 0.062
grid_size = 200         # 网格大小
dt = 1.0                # 时间步长
total_steps = 20000     # 总步数
steps_per_frame = 50    # 每帧内迭代次数
gamma_dot = 2           # 剪切速率
dt_step = 0.02          # 单帧物理时间
startflow = 0           # 何时开始流场

# ----------------------------------------------------------------------------
# 空间网格
# ----------------------------------------------------------------------------
x = np.linspace(-1, 1, grid_size)
y = np.linspace(-1, 1, grid_size)
X, Y = np.meshgrid(x, y)

# ----------------------------------------------------------------------------
# Laplacian（周期边界）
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
# 初始条件：U=1, V 为条纹+噪声
# ----------------------------------------------------------------------------
def init_conditions(size, stripe_freq=6, noise_amp=0.02):
    U = np.ones((size, size))
    x_lin = np.linspace(0, 2 * np.pi, size)
    X_tile = np.tile(x_lin, (size, 1))
    V = 0.25 * (1 + 0.5 * np.sin(stripe_freq * X_tile))
    V += noise_amp * (np.random.rand(size, size) - 0.5)
    return U, V

U, V = init_conditions(grid_size)

# ----------------------------------------------------------------------------
# Matplotlib 图像设置
# ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
caxU = ax1.imshow(U, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax1.set_title('U concentration'); ax1.axis('off')
caxV = ax2.imshow(V, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax2.set_title('V concentration'); ax2.axis('off')

# ----------------------------------------------------------------------------
# 剪切流场函数
# ----------------------------------------------------------------------------
def flow(Z):
    shift_phys = gamma_dot * Y[:, 0] * dt_step
    shift_pix  = shift_phys * (grid_size - 1) / 2
    Z_new = np.empty_like(Z)
    for j in range(grid_size):
        s = shift_pix[j]
        i_int = int(np.floor(s))
        frac  = s - i_int
        row_int  = np.roll(Z[j], -i_int)
        row_next = np.roll(row_int, -1)
        Z_new[j] = (1 - frac) * row_int + frac * row_next
    return Z_new

# ----------------------------------------------------------------------------
# 更新函数
# ----------------------------------------------------------------------------
def update(frame):
    global U, V
    # 1) 反应-扩散迭代
    for _ in range(steps_per_frame):
        Lu  = laplacian(U)
        Lv  = laplacian(V)
        UV2 = U * V * V
        U += (Du * Lu - UV2 + F * (1 - U)) * dt
        V += (Dv * Lv + UV2 - (F + k) * V) * dt
        np.clip(U, 0, 1, out=U)
        np.clip(V, 0, 1, out=V)
    # 2) 剪切流场
    if frame * steps_per_frame > startflow:
        U[:] = flow(U)
        V[:] = flow(V)
    # 3) 更新图像
    caxU.set_data(U)
    caxV.set_data(V)
    fig.suptitle(f"Step {frame * steps_per_frame}")
    return caxU, caxV

# ----------------------------------------------------------------------------
# 创建动画
# ----------------------------------------------------------------------------
frames = total_steps // steps_per_frame
anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)

# ----------------------------------------------------------------------------
# 保存为 GIF
# ----------------------------------------------------------------------------
writer = PillowWriter(fps=20)       # 50ms 间隔 → 20 fps
anim.save('gray_scott_shear2.gif', writer=writer, dpi=150)

# ----------------------------------------------------------------------------
# 最后显示
# ----------------------------------------------------------------------------
plt.show()
