import numpy as np
import matplotlib.pyplot as plt
import os
import math as mt

# ======================================================
# 1. データ読み込み設定とパス
# ======================================================

# shot_no=1 のデータを想定
shot_no = 1
# データディレクトリのパスを、実際のディレクトリ名 'data_1' に合わせる
dir = f'./MHW_data/data{shot_no}/'

# プロット保存用ディレクトリ
output_dir = './plots_reproduced_full'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"プロット保存ディレクトリ '{output_dir}' を作成しました。")

# ======================================================
# 2. データ読み込み (FileNotFoundError時に処理を中断)
# ======================================================
print(f"データファイル ({dir} から) の読み込みを開始します...")
try:
    phi_evo = np.load(dir + 'phi_evo.npy')
    N_evo = np.load(dir + 'N_evo.npy')
    t_arr = np.load(dir + 't_arr.npy')
    x_arr = np.load(dir + 'x_arr.npy')
    y_arr = np.load(dir + 'y_arr.npy')
    # params.npy はリストとしてロード
    params = np.load(dir + 'params.npy', allow_pickle=True)
    [nx_orig, ny_orig, lx_orig, ly_orig, nt_orig, dt_orig, kap, alph, mu, nu] = params
except FileNotFoundError as e:
    print("\n" + "="*50)
    print("!!! データファイルが見つかりません (FileNotFoundError) !!!")
    print(f"期待されるパス: {e.filename}")
    print(f"データファイルを '{dir}' に配置してください。")
    print("="*50 + "\n")
    exit()

# analysis.py の変換を再現: [t, y, x] -> [t, x, y]
phi_evo = np.transpose(phi_evo, (0, 2, 1))
N_evo = np.transpose(N_evo, (0, 2, 1))

# ======================================================
# 3. 必要な関数と配列の再定義を再現
# ======================================================

# analysis.py の中の再定義を再現
t_max = 4000
# phi_evoの形状に基づいて、時間軸のサイズと最終インデックスを計算
N_t = phi_evo.shape[0] 
t = np.linspace(0, t_max, N_t) 
LAST_IDX = N_t - 1 

# lx, ly の再定義 (analysis.py の後半の定義を適用)
delta_x = 2 * np.pi / 0.15
delta_y = 32 * np.pi

# Plot 1-3で使用された初期のlx, ly定義（0から正の範囲）を再現
lx_orig_plot = np.linspace(0, delta_x, phi_evo.shape[1])
ly_orig_plot = np.linspace(0, delta_y, phi_evo.shape[2])

# Plot 4-6で使用された新しいlx, ly定義（負から正の範囲）を再現
lx_new_plot = np.linspace(-delta_x, delta_x, phi_evo.shape[1])
ly_new_plot = np.linspace(-delta_y, delta_y, phi_evo.shape[2])


def cal_ZF_comp(phi):
    """Zonal Flow成分 (y方向平均) の計算"""
    phi_ZF=np.mean(phi,axis=2)
    dum1, dum2, dum3 =phi.shape
    expanded_data = np.expand_dims(phi_ZF, axis=2)
    result = np.repeat(expanded_data, dum3, axis=2)
    return result

def cal_ST_comp(phi):
    """Streamer成分 (x方向平均) の計算"""
    phi_ST=np.mean(phi,axis=1)
    dum1, dum2, dum3 =phi.shape
    expanded_data = np.expand_dims(phi_ST, axis=1)
    result = np.repeat(expanded_data, dum2, axis=1)
    return result

def cal_x_derivative(phi,x_arr):
    """analysis.py の中央差分 (周期境界を考慮した近似) を再現"""
    dx_phi=np.zeros_like(phi)
    # x_arr のサイズが小さい場合にエラー回避しつつ、オリジナルコードのロジックを再現
    if x_arr.size < 4:
        dx = x_arr[1] - x_arr[0] if x_arr.size > 1 else 1.0
        dx_phi = np.gradient(phi, dx, axis=1)
        return dx_phi
    
    dx=x_arr[2]-x_arr[0]
    N_x=x_arr.size
    dx_phi[:,1:N_x-2,:]=(phi[:,2:N_x-1,:]-phi[:,0:N_x-3,:])/dx
    dx_phi[:,0,:]=(phi[:,1,:]-phi[:,N_x-1,:])/dx
    dx_phi[:,N_x-1,:]=(phi[:,0,:]-phi[:,N_x-2,:])/dx
    dx_phi[:,N_x-2,:]=(phi[:,N_x-1,:]-phi[:,N_x-3,:])/dx
    return dx_phi

def cal_y_derivative(phi,y_arr):
    """analysis.py の中央差分 (周期境界を考慮した近似) を再現"""
    dy_phi=np.zeros_like(phi)
    # y_arr のサイズが小さい場合にエラー回避しつつ、オリジナルコードのロジックを再現
    if y_arr.size < 4:
        dy = y_arr[1] - y_arr[0] if y_arr.size > 1 else 1.0
        dy_phi = np.gradient(phi, dy, axis=2)
        return dy_phi
        
    dy=y_arr[2]-y_arr[0]
    N_y=y_arr.size
    dy_phi[:,:,1:N_y-2]=(phi[:,:,2:N_y-1]-phi[:,:,0:N_y-3])/dy
    dy_phi[:,:,0]=(phi[:,:,1]-phi[:,:,N_y-1])/dy
    dy_phi[:,:,N_y-1]=(phi[:,:,0]-phi[:,:,N_y-2])/dy
    dy_phi[:,:,N_y-2]=(phi[:,:,N_y-1]-phi[:,:,N_y-3])/dy
    return dy_phi

def cal_energy(N,phi,x_arr_in,y_arr_in):
    """analysis.py のエネルギー計算関数を再現 (1_2 -> 0.5に修正)"""
    phi_ZF=cal_ZF_comp(phi)
    N_ZF=cal_ZF_comp(N)
    phi_ST=cal_ST_comp(phi)
    N_ST=cal_ST_comp(N)

    phi_turb=phi-phi_ZF-phi_ST
    N_turb=N-N_ZF-N_ST

    dx_phi_ZF=cal_x_derivative(phi_ZF,x_arr_in)
    dx_phi_turb=cal_x_derivative(phi_turb,x_arr_in)
    dy_phi_turb=cal_y_derivative(phi_turb,y_arr_in)
    dy_phi_ST=cal_y_derivative(phi_ST,y_arr_in)

    # 1_2 を 0.5 に修正
    E_turb=0.5*np.sum(np.sum(dx_phi_turb**2+dy_phi_turb**2+N_turb**2,axis=2),axis=1)
    E_ZF=0.5*np.sum(np.sum(dx_phi_ZF**2,axis=2),axis=1)
    E_ST=0.5*np.sum(np.sum(dy_phi_ST**2,axis=2),axis=1)
    return E_turb, E_ZF, E_ST

# ZF/ST/Turbulent成分の計算 (フルサイズ)
phi_ZF = cal_ZF_comp(phi_evo)
phi_ST = cal_ST_comp(phi_evo)
phi_turb = phi_evo - phi_ZF - phi_ST

N_ZF = cal_ZF_comp(N_evo)
N_ST = cal_ST_comp(N_evo)
N_turb = N_evo - N_ZF - N_ST


# ======================================================
# 4. プロット再現 (全14種類)
# ======================================================

print("\nプロットの再現を開始します (ファイル保存のみ)...")


# --- 1. phi (t, y) のコンタープロット (X固定) ---
plt.figure(figsize=(10, 8))
X, Y = np.meshgrid(t, ly_orig_plot)
contour = plt.contourf(X, Y, phi_evo[:, 0, :].T, 100, cmap='hot')
plt.title("phi (nu=0)")
plt.xlabel('Time (t)')
plt.ylabel('Y')
plt.colorbar(contour, label='phihst_mean')
plt.savefig(os.path.join(output_dir, '01_phi_t_y_contour_x0.png'))
plt.close()
print(" -> 01_phi_t_y_contour_x0.png 保存完了")

# --- 2. phi (t, x) のコンタープロット (Y固定) ---
plt.figure(figsize=(15, 7))
X, Y = np.meshgrid(t, lx_orig_plot) 
contour = plt.contourf(X, Y, phi_evo[:, :, 0].T, 100, cmap='hot')
contour.set_clim(-0.03, 0.03)
plt.xlabel('Time (t)')
plt.ylabel('X')
plt.colorbar(contour)
plt.savefig(os.path.join(output_dir, '02_phi_t_x_contour_y0.png'))
plt.close()
print(" -> 02_phi_t_x_contour_y0.png 保存完了")

# --- 3. phi (x, y) のコンタープロット (t=1800 -> t=最終ステップ付近に修正) ---
bt_idx = LAST_IDX 
X, Y = np.meshgrid(lx_orig_plot, ly_orig_plot)
plt.figure(figsize=(10, 8))
contour = plt.contourf(X, Y, phi_evo[bt_idx, :, :].T, 100, cmap='hot')
plt.title(f"Contour plot of phihist at t_idx={bt_idx} (nu=0.18, alpha=0.2)")
plt.ylabel('X (lx)')
plt.xlabel('Y (ly)')
plt.colorbar(contour, label='phihst_mean')
plt.savefig(os.path.join(output_dir, '03_phi_xy_t_last_orig_range.png'))
plt.close()
print(" -> 03_phi_xy_t_last_orig_range.png 保存完了")

# --- 4. phi (t, y) のコンタープロット (-Range to +Range, Y固定) ---
plt.figure(figsize=(15, 7))
X, Y = np.meshgrid(t, ly_new_plot)
contour = plt.contourf(X, Y, phi_evo[:, :, 0].T, 100, cmap='hot')
contour.set_clim(-0.03, 0.03)
plt.xlabel('t', fontsize=20)
plt.ylabel('y', fontsize=20)
plt.tick_params(axis='both', which='major', labelsize=15)
plt.savefig(os.path.join(output_dir, '04_phi_t_y_contour_new_range.png'))
plt.close()
print(" -> 04_phi_t_y_contour_new_range.png 保存完了")

# --- 5. phi (x, y) のコンタープロット (t=1800 -> t=最終ステップ付近に修正) ---
bt_idx = LAST_IDX 
X, Y = np.meshgrid(lx_new_plot, ly_new_plot)
plt.figure(figsize=(10, 8))
contour = plt.contourf(X, Y, phi_evo[bt_idx, :, :].T, 100, cmap='hot')
contour.set_clim(-0.03, 0.03)
plt.title(f"Contour plot of phihist at t_idx={bt_idx} (nu=0.18, alpha=0.1)")
plt.ylabel('X (lx)')
plt.xlabel('Y (ly)')
plt.colorbar(contour, label='phihst_mean')
plt.savefig(os.path.join(output_dir, '05_phi_xy_t_last_new_range.png'))
plt.close()
print(" -> 05_phi_xy_t_last_new_range.png 保存完了")

# --- 6. phi (x, y) のサブプロット (複数の時刻を、最終ステップ付近に修正) ---
fig, axes = plt.subplots(2, 3, figsize=(16, 12))
# サイズ 40 に合わせて、均等な間隔と最終ステップを含むインデックスに修正
time_indices = np.linspace(0, LAST_IDX, 6, dtype=int)
X, Y = np.meshgrid(lx_new_plot, ly_new_plot)

for i in range(2):
    for j in range(3):
        idx = i * 3 + j
        time_idx = time_indices[idx]
        contour = axes[i][j].contourf(X, Y, phi_evo[time_idx, :, :].T, 100, cmap='hot')
        axes[i][j].set_xlim(-delta_x, delta_x)
        axes[i][j].set_ylim(-delta_y, delta_y)
        axes[i][j].set_title(f't_idx = {time_idx}')

fig.colorbar(contour, ax=axes.ravel().tolist(), orientation='horizontal', fraction=0.05, label='phihst_mean')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '06_phi_xy_multiple_times_subgrid.png'))
plt.close()
print(" -> 06_phi_xy_multiple_times_subgrid.png 保存完了")

# --- 7. phi_ST (t, y) のコンタープロット ---
plt.figure(figsize=(15, 7))
X, Y = np.meshgrid(t_arr, y_arr) 
contour = plt.contourf(X, Y, phi_ST[:, 0, :].T, 100, cmap='hot')
plt.title('phi_ST(y,t) Contour Plot　alpha=1.0, nu=0.25')
plt.xlabel('Time (t)', fontsize=15)
plt.ylabel('Y', fontsize=15)
plt.colorbar(contour, label='phi_ST value')
plt.savefig(os.path.join(output_dir, '07_phi_ST_t_y_contour.png'))
plt.close()
print(" -> 07_phi_ST_t_y_contour.png 保存完了")

# --- 8. Gamma_x_ZF (t, x) のコンタープロット (間引き::3) ---
# 間引き (::3) された配列の準備
t_arr_sub3 = t_arr[::3]
x_arr_sub3 = x_arr[::3]
y_arr_sub3 = y_arr[::3]
phi_turb_sub3 = phi_turb[::3, ::3, ::3]
N_evo_sub3 = N_evo[::3, ::3, ::3]

dx_phi_turb_sub3 = cal_x_derivative(phi_turb_sub3, x_arr_sub3)
dy_phi_turb_sub3 = cal_y_derivative(phi_turb_sub3, y_arr_sub3)
Gamma_x_sub3 = -N_evo_sub3 * dy_phi_turb_sub3
Gama_x_ZF_sub3 = cal_ZF_comp(Gamma_x_sub3)

plt.subplots(figsize=(3, 5))
contour = plt.contourf(x_arr_sub3, t_arr_sub3, Gama_x_ZF_sub3[:, :, 1], 50, cmap='hot')
cbar = plt.colorbar(contour, shrink=0.8, pad=0.1)
plt.subplots_adjust(right=1.2)
plt.xlabel('x')
plt.ylabel('t')
plt.savefig(os.path.join(output_dir, '08_Gamma_x_ZF_t_x_contour_sub3.png'))
plt.close()
print(" -> 08_Gamma_x_ZF_t_x_contour_sub3.png 保存完了")

# --- 9. dx_phi_turb**2 のコンタープロット (t, y) ---
plt.figure(figsize=(10, 8))
# dy_phi_turb[:, 1, :]**2 は (t_sub3, y_sub3) の形状
contour = plt.contourf(dy_phi_turb_sub3[:, 1, :]**2) # y_index vs t_index
cbar = plt.colorbar(shrink=0.8, pad=0.1)
plt.subplots_adjust(right=1.2)
plt.title('$|\\nabla_x \phi_{turb}|^2$ Contour (y-index vs t-index)')
plt.xlabel('y_index')
plt.ylabel('t_index')
plt.savefig(os.path.join(output_dir, '09_dy_phi_turb_sq_contour.png'))
plt.close()
print(" -> 09_dy_phi_turb_sq_contour.png 保存完了")

# --- 10. phi_ZF, phi_ST, phi_turb のコンタープロット (t=1800 -> t=最終ステップ付近に修正) ---
bt = LAST_IDX 
plt.figure(figsize=(15, 5))

# phi_ZF
plt.subplot(1, 3, 1)
plt.contourf(x_arr, y_arr, phi_ZF[bt, :, :].T, cmap='hot')
plt.title(f'$\phi_{{ZF}}$ at t_idx={bt}')
plt.xlabel('x'); plt.ylabel('y')
plt.colorbar()

# phi_ST
plt.subplot(1, 3, 2)
plt.contourf(x_arr, y_arr, np.squeeze(phi_ST[bt, :, :].T), cmap='hot')
plt.title(f'$\phi_{{ST}}$ at t_idx={bt}')
plt.xlabel('x'); plt.ylabel('y')
plt.colorbar()

# phi_turb
plt.subplot(1, 3, 3)
plt.contourf(x_arr, y_arr, np.squeeze(phi_turb[bt, :, :].T), 100, cmap='hot')
plt.title(f'$\phi_{{turb}}$ at t_idx={bt}')
plt.xlabel('x'); plt.ylabel('y')
plt.colorbar()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '10_phi_components_xy_t_last_subgrid.png'))
plt.close()
print(" -> 10_phi_components_xy_t_last_subgrid.png 保存完了")

# --- 11. V_y_ZF (x) のラインプロット (t=500 -> t=間引き後の適切なインデックスに修正) ---
V_y_ZF = cal_x_derivative(phi_ZF[::3,::3,::3], x_arr_sub3)
# 間引き後のサイズ (N_t/3) の約80%のインデックスを使用
bt_sub3 = int(LAST_IDX / 3 * 0.8) 
plt.figure(figsize=(10, 6))
plt.plot(x_arr_sub3, V_y_ZF[bt_sub3, :, 1], 'b')
plt.title(f'ZF Velocity $V_y^{{ZF}}(x)$ at t index {bt_sub3} (sub3)')
plt.xlabel('x')
plt.ylabel('$V_y^{ZF}$')
plt.savefig(os.path.join(output_dir, '11_Vy_ZF_x_t_line.png'))
plt.close()
print(" -> 11_Vy_ZF_x_t_line.png 保存完了")


# --- 12. エネルギーの時間発展 (E_turb, E_ZF, E_ST) ---
# 間引き (::2) のデータに必要な変数をここで定義する
# NameError: name 'x_arr_sub2' is not defined. を解消するため。
x_arr_sub2 = x_arr[::2]
t_arr_sub2 = t_arr[::2]

# 間引き (::2) のデータを使用
E_turb, E_ZF, E_ST = cal_energy(N_evo[::2, ::2, ::2], phi_evo[::2, ::2, ::2], x_arr_sub2, y_arr[::2])
# t_arr_sub2 は上で定義済み

plt.figure(figsize=(10, 6))
plt.semilogy(t_arr_sub2, E_turb, 'r', label='turb')
plt.semilogy(t_arr_sub2, E_ZF, 'b', label='ZF')
plt.semilogy(t_arr_sub2, E_ST, 'k', label='ST')
plt.legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0.)
plt.title('Energy Time Evolution (Semilogy)')
plt.xlabel('t')
plt.ylabel('Energy')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '12_energy_time_evolution_semilogy.png'))
plt.close()
print(" -> 12_energy_time_evolution_semilogy.png 保存完了")


# --- 13. Gamma_x_ZF (t, x) のコンタープロット (間引き::2) ---
# NameError: name 'x_arr_sub2' is not defined. を解消するため、上で定義された変数を使用

phi_evo_sub2 = phi_evo[::2]
N_evo_sub2 = N_evo[::2]
y_arr_sub2 = y_arr[::2]

phi_turb_sub2 = phi_evo_sub2 - cal_ZF_comp(phi_evo_sub2) - cal_ST_comp(phi_evo_sub2)
dx_phi_turb = cal_x_derivative(phi_turb_sub2, x_arr_sub2)
dy_phi_turb = cal_y_derivative(phi_turb_sub2, y_arr_sub2)
Gamma_x = -N_evo_sub2 * dy_phi_turb
Gama_x_ZF = cal_ZF_comp(Gamma_x)

plt.subplots(figsize=(3, 5))
# TypeError: Length of x (32) must match number of columns in z (64) を解消するため、
# Gama_x_ZF の x軸 (第2軸) にも間引き [:, ::2, 1] を適用
contour = plt.contourf(x_arr_sub2, t_arr_sub2, Gama_x_ZF[:, ::2, 1], 50, cmap='hot') 
cbar = plt.colorbar(contour, shrink=0.8, pad=0.1)
plt.subplots_adjust(right=1.2)
plt.title('$\Gamma_x^{ZF}$ Contour Plot (sub2)')
plt.xlabel('x')
plt.ylabel('t')
plt.savefig(os.path.join(output_dir, '13_Gamma_x_ZF_t_x_contour_sub2.png'))
plt.close()
print(" -> 13_Gamma_x_ZF_t_x_contour_sub2.png 保存完了")

# --- 14. E vs nu のラインプロット (4枚) ---
# 直書きデータを使用
nu1 = [0, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29]
E_turb1 = [3625.265, 7582.445, 6792.131, 5102.548, 3741.816, 2524.78, 1953.1153, 1610.7582, 1188.957, 0.706408, 0.10341, 0.07955, 0.077395, 0.07652, 0.07587, 0.07535, 0.0749, 0.07457, 0.07429]
E_ZF1 = [482341.39, 5562.757, 3012.9859, 1545.5553, 1139.442, 726.0297, 424.158693450116, 174.895054902459, 101.9696, 3.28907, 6.84397, 1.3139, 4.09845, 2.62724, 1.8287, 1.29645, 9.294598, 6.7285, 4.91471]
E_ST1 = [1133.48696, 4933.627, 4733.946, 4106.5877, 2611.1628, 2513.7015, 1605.79791482747, 2326.25982668884, 1668.35387079238, 12.0718, 0.4392, 0.03314, 0.01288, 0.01084, 0.01002, 0.00937, 0.00879, 0.008274, 0.007808]

plt.figure(figsize=(15, 5))

# E_turb vs nu
plt.subplot(1, 4, 1)
plt.plot(nu1, E_turb1)
plt.title('$E_{turb}$ vs $\\nu$')
plt.xlabel('nu')
plt.ylabel('Energy_turb')

# E_ZF vs nu
plt.subplot(1, 4, 2)
plt.plot(nu1, E_ZF1)
plt.title('$E_{ZF}$ vs $\\nu$')
plt.xlabel('nu')
plt.ylabel('Energy_ZF')

# E_ST vs nu
plt.subplot(1, 4, 3)
plt.plot(nu1, E_ST1)
plt.title('$E_{ST}$ vs $\\nu$')
plt.xlabel('nu')
plt.ylabel('Energy_ST')

# All Energies vs nu (Overlay)
plt.subplot(1, 4, 4)
plt.plot(nu1, E_turb1, label='$E_{turb}$')
plt.plot(nu1, E_ST1, label='$E_{ST}$')
plt.plot(nu1, E_ZF1, label='$E_{ZF}$')
plt.title('All Energies vs $\\nu$')
plt.xlabel('nu')
plt.ylabel('Energy')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '14_all_energies_vs_nu_subgrid.png'))
plt.close()
print(" -> 14_all_energies_vs_nu_subgrid.png 保存完了")

print("\n🎉 全てのプロットの再現とファイル保存が完了しました。")
print(f"画像ファイルはディレクトリ '{output_dir}' に保存されています。")
