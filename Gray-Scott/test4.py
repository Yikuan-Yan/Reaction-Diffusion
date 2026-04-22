import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import map_coordinates

# 参数同之前
Du = 0.16
Dv = 0.08
F = 0.06
k = 0.0606

grid_size = 200
x = np.linspace(-1, 1, grid_size)
y = np.linspace(-1, 1, grid_size)
X, Y = np.meshgrid(x, y)

dt = 1.0
total_steps = 30000
steps_per_frame = 50

# 漩涡流参数
Gamma = 100.0     # 环量，调节流速大小
dt_step = 0.02

startflow = 800
endflow = total_steps

record = 0
frame = 0

center = (grid_size - 1) / 2
radius = center * 0.95
y_idx, x_idx = np.indices((grid_size, grid_size))
dist = np.sqrt((x_idx - center)**2 + (y_idx - center)**2)
mask = dist <= radius

def laplacian(Z):
    Z_new = np.zeros_like(Z)
    Z_new[1:-1,1:-1] = (
        Z[:-2,1:-1] + Z[2:,1:-1] +
        Z[1:-1,:-2] + Z[1:-1,2:] -
        4 * Z[1:-1,1:-1]
    )
    Z_new *= mask
    return Z_new

def init_conditions(size, stripe_freq=6, noise_amp=0.02):
    U = np.ones((size, size))
    x_lin = np.linspace(0, 2*np.pi, size)
    X_tile = np.tile(x_lin, (size,1))
    V = 0.25 * (1 + 0.5 * np.sin(stripe_freq * X_tile))
    V += noise_amp * (np.random.rand(size, size) - 0.5)
    return U, V

U, V = init_conditions(grid_size)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10,5))
caxU = ax1.imshow(U, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax1.set_title('U concentration')
ax1.axis('off')
caxV = ax2.imshow(V, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax2.set_title('V concentration')
ax2.axis('off')

def vortex_flow_free_vortex(Z, frame):
    # 计算极坐标系（相对于中心）
    y_idx, x_idx = np.indices(Z.shape)
    x_c = x_idx - center
    y_c = y_idx - center
    r = np.sqrt(x_c**2 + y_c**2)
    theta = np.arctan2(y_c, x_c)

    # 防止r=0除零，设置最小半径
    r_safe = np.where(r < 1e-3, 1e-3, r)

    # 计算速度切向分量 v_theta = Gamma/(2*pi*r)
    v_theta = Gamma / (2 * np.pi * r_safe)

    # 位移量，逆向追踪：移动距离 = velocity * dt_step
    # 方向切向为 theta+pi/2，逆流是负方向
    dx = -v_theta * np.sin(theta) * dt_step * (grid_size - 1) / 2
    dy =  v_theta * np.cos(theta) * dt_step * (grid_size - 1) / 2

    # 计算追踪点坐标
    x_new = x_idx + dx
    y_new = y_idx + dy

    # 插值采样，边界外用nearest补充
    Z_new = map_coordinates(Z, [y_new, x_new], order=1, mode='nearest')
    Z_new[~mask] = Z[~mask]  # 圆外保持不变

    return Z_new

def update(f):
    global U, V, frame, record
    record += 1

    for _ in range(steps_per_frame):
        Lu = laplacian(U)
        Lv = laplacian(V)
        UV2 = U * V * V

        U_new = U.copy()
        V_new = V.copy()

        U_new[mask] += (Du * Lu[mask] - UV2[mask] + F * (1 - U[mask])) * dt
        V_new[mask] += (Dv * Lv[mask] + UV2[mask] - (F + k) * V[mask]) * dt

        np.clip(U_new, 0, 1, out=U_new)
        np.clip(V_new, 0, 1, out=V_new)

        U, V = U_new, V_new

    current_step = frame * steps_per_frame
    if startflow < current_step < endflow:
        U = vortex_flow_free_vortex(U, frame)
        V = vortex_flow_free_vortex(V, frame)

    caxU.set_data(U)
    caxV.set_data(V)
    fig.suptitle(f"Step {current_step} | Record {record}")

    frame += 1
    return caxU, caxV

frames = total_steps // steps_per_frame
anim = FuncAnimation(fig, update, frames=frames, interval=100, blit=False, repeat=False)

# 保存GIF
writer = PillowWriter(fps=20)
anim.save('gray_scott_vortex.gif', writer=writer, dpi=150)

plt.show()
