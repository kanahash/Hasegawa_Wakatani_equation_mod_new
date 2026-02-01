import os
import numpy as np
import scipy.fft as sf
import matplotlib.pyplot as plt

# ==========================================
# 1. パラメータ設定
# ==========================================
nx, ny = 256, 256
lx = 2 * np.pi / 0.15
ly = 32 * np.pi
nt = 150000
isav = 500
dt = 0.0001

kap = 1.0
alph = 8.0
mu = 1e-4
nu = 0.0

shot_no = 8

# ==========================================
# 2. 保存ディレクトリ
# ==========================================
base_dir = os.path.join(os.getcwd(), "MHW_data")
save_dir = os.path.join(base_dir, f"data{shot_no}")
os.makedirs(save_dir, exist_ok=True)
print(f"save_dir = {save_dir}")

# ==========================================
# 3. グリッド定義
# ==========================================
dx = lx / nx
dy = ly / ny
x_arr = np.arange(nx) * dx
y_arr = np.arange(ny) * dy

# ---- フーリエ波数（重要：indexing="ij"） ----
kx = 2 * np.pi / lx * np.r_[np.arange(nx//2), np.arange(-nx//2, 0)]
ky = 2 * np.pi / ly * np.r_[np.arange(ny//2), np.arange(-ny//2, 0)]

kxd = np.r_[np.ones(nx//3), np.zeros(nx//3 + nx % 3), np.ones(nx//3)]
kyd = np.r_[np.ones(ny//3), np.zeros(ny//3 + ny % 3), np.ones(ny//3)]

KX, KY = np.meshgrid(kx, ky, indexing="ij")
KX2 = KX**2
KY2 = KY**2

KXD, KYD = np.meshgrid(kxd, kyd, indexing="ij")

# ==========================================
# 4. 非線形項
# ==========================================
def adv(zetaf, nf):
    with np.errstate(divide="ignore", invalid="ignore"):
        phif = zetaf / (-(KX2 + KY2))
    phif[0, 0] = 0.0

    phi = np.real(sf.ifft2(phif))
    n   = np.real(sf.ifft2(nf))

    # ---- Zonal average : y平均（重要） ----
    phiz = np.mean(phi, axis=1, keepdims=True)
    nz   = np.mean(n,   axis=1, keepdims=True)

    # ---- 微分 ----
    phix  = np.real(sf.ifft2(1j * KX * phif * KXD * KYD))
    phiy  = np.real(sf.ifft2(1j * KY * phif * KXD * KYD))
    zetax = np.real(sf.ifft2(1j * KX * zetaf * KXD * KYD))
    zetay = np.real(sf.ifft2(1j * KY * zetaf * KXD * KYD))
    nnx   = np.real(sf.ifft2(1j * KX * nf * KXD * KYD))
    nny   = np.real(sf.ifft2(1j * KY * nf * KXD * KYD))

    # ---- MHW 方程式 ----
    advf = (
        -(phix * zetay - phiy * zetax)
        + alph * ((phi - phiz) - (n - nz))
        - nu * np.real(sf.ifft2(zetaf))
    )

    advg = (
        -(phix * nny - phiy * nnx)
        + alph * ((phi - phiz) - (n - nz))
        - kap * phiy
    )

    return sf.fft2(advf), sf.fft2(advg)

# ==========================================
# 5. メインソルバー
# ==========================================
def MHW(phi, n):
    phif = sf.fft2(phi)
    nf   = sf.fft2(n)
    zetaf = -(KX2 + KY2) * phif

    steps_to_save = nt // isav
    phihst  = np.zeros((steps_to_save, nx, ny))
    nhst    = np.zeros((steps_to_save, nx, ny))
    zetahst = np.zeros((steps_to_save, nx, ny))

    phihst[0]  = np.real(sf.ifft2(phif))
    nhst[0]    = np.real(sf.ifft2(nf))
    zetahst[0] = np.real(sf.ifft2(zetaf))

    for it in range(1, nt):
        decay = np.exp(-mu * (KX2 + KY2)**2 * dt)
        zetaf *= decay
        nf    *= decay

        gw1, ga1 = adv(zetaf, nf)
        gw2, ga2 = adv(zetaf + 0.5 * dt * gw1, nf + 0.5 * dt * ga1)
        gw3, ga3 = adv(zetaf + 0.5 * dt * gw2, nf + 0.5 * dt * ga2)
        gw4, ga4 = adv(zetaf + dt * gw3, nf + dt * ga3)

        zetaf += dt * (gw1 + 2*gw2 + 2*gw3 + gw4) / 6
        nf    += dt * (ga1 + 2*ga2 + 2*ga3 + ga4) / 6

        if it % isav == 0:
            idx = it // isav
            with np.errstate(divide="ignore", invalid="ignore"):
                phif = zetaf / (-(KX2 + KY2))
            phif[0, 0] = 0.0

            phihst[idx]  = np.real(sf.ifft2(phif))
            nhst[idx]    = np.real(sf.ifft2(nf))
            zetahst[idx] = np.real(sf.ifft2(zetaf))

            if idx % 10 == 0:
                print(f"Progress: {it}/{nt}")

    return phihst, nhst, zetahst

# ==========================================
# 6. 実行
# ==========================================
if __name__ == "__main__":
    np.random.seed(42)
    phi_init = 0.1 * np.random.randn(nx, ny)
    n_init   = 0.1 * np.random.randn(nx, ny)

    phihst, nhst, zetahst = MHW(phi_init, n_init)

    np.save(os.path.join(save_dir, "phi_evo.npy"), phihst)
    np.save(os.path.join(save_dir, "N_evo.npy"), nhst)
    np.save(os.path.join(save_dir, "zeta_evo.npy"), zetahst)
    np.save(os.path.join(save_dir, "x_arr.npy"), x_arr)
    np.save(os.path.join(save_dir, "y_arr.npy"), y_arr)

    t_arr = np.arange(0, nt * dt, dt * isav)
    np.save(os.path.join(save_dir, "t_arr.npy"), t_arr)

    params = [nx, ny, lx, ly, nt, dt, kap, alph, mu, nu]
    np.save(os.path.join(save_dir, "params.npy"), params)

    print("Simulation finished and data saved.")

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(zetahst[-1].T, origin="lower", aspect="auto")
    plt.colorbar()
    plt.title("zeta (final)")

    plt.subplot(1,2,2)
    plt.imshow(nhst[-1].T, origin="lower", aspect="auto")
    plt.colorbar()
    plt.title("n (final)")
    plt.tight_layout()
    plt.show()
