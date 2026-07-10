import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time

R = 0.35 
c = 3e10  
Tw = 1800  
T0 = 8000  
p = 2
Imax = 300
Tmax = 80e-6

eps = 1e-6
N = 100
h = R / N
M = 1200
tau = 200e-6 / M
koef = tau / h

T_data = np.array([2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000])
sigma_data = np.array([0.309e-3, 0.309e-2, 0.309e-1, 0.270e-0, 0.205e+1, 0.606e+1, 
                       0.120e+2, 0.199e+2, 0.296e+2, 0.411e+2, 0.541e+2])
lambda_data = np.array([0.381e-3, 0.381e-3, 0.381e-3, 0.448e-3, 0.577e-3, 0.733e-3, 
                        0.131e-2, 0.218e-2, 0.358e-2, 0.562e-2, 0.832e-2])
c_data = np.array([1.90e-3, 1.90e-3, 0.95e-3, 0.75e-3, 0.64e-3, 0.61e-3, 0.66e-3, 
                   0.66e-3, 1.15e-3, 1.79e-3, 2.02e-3])
k_data_1 = np.array([8.200E-03, 2.768E-02, 6.560E-02, 1.281E-01, 2.214E-01, 
                     3.516E-01, 5.248E-01, 7.472E-01, 1.025E+00])
k_data_2 = np.array([1.600E+01, 5.400E+01, 1.280E+02, 2.500E+02, 4.320E+02,
                     6.860E+02, 1.024E+03, 1.458E+03, 2.000E+03])

k_val = k_data_1
def T(r):
    return (Tw - T0) * np.power(r / R, p) + T0

def Up_T(T_input):
    return 3.084 * 1e-4 / (np.exp(4.799 * 1e4 / T_input) - 1)

def k_T(T_input):
    T_val_k = [2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    T_val_log = np.log(T_val_k)
    k_val_ln = np.log(k_val)

    Tr = np.log(T_input)
    for i in range(len(T_val_log) - 1):
        if T_val_log[i] <= Tr <= T_val_log[i + 1]:
            T1, T2 = T_val_log[i], T_val_log[i + 1]
            k1, k2 = k_val_ln[i], k_val_ln[i + 1]
            k_interpolated = k1 + (Tr - T1) * (k2 - k1) / (T2 - T1)
            return np.exp(k_interpolated)

    if Tr < T_val_log[0]:
        return k_val[0]
    elif Tr > T_val_log[-1]:
        return k_val[-1]

def sigma_T(T_input):
    T_val_log = np.log(T_data)
    sigma_val_ln = np.log(sigma_data)

    Tr = np.log(T_input)
    for i in range(len(T_val_log) - 1):
        if T_val_log[i] <= Tr <= T_val_log[i + 1]:
            T1, T2 = T_val_log[i], T_val_log[i + 1]
            s1, s2 = sigma_val_ln[i], sigma_val_ln[i + 1]
            sigma_interpolated = s1 + (Tr - T1) * (s2 - s1) / (T2 - T1)
            return np.exp(sigma_interpolated)

    if Tr < T_val_log[0]:
        return sigma_data[0]
    elif Tr > T_val_log[-1]:
        return sigma_data[-1]

def lambda_T(T_input):
    T_val_log = np.log(T_data)
    lambda_val_ln = np.log(lambda_data)

    Tr = np.log(T_input)
    for i in range(len(T_val_log) - 1):
        if T_val_log[i] <= Tr <= T_val_log[i + 1]:
            T1, T2 = T_val_log[i], T_val_log[i + 1]
            l1, l2 = lambda_val_ln[i], lambda_val_ln[i + 1]
            lambda_interpolated = l1 + (Tr - T1) * (l2 - l1) / (T2 - T1)
            return np.exp(lambda_interpolated)

    if Tr < T_val_log[0]:
        return lambda_data[0]
    elif Tr > T_val_log[-1]:
        return lambda_data[-1]

def c_T(T_input):
    for i in range(len(T_data) - 1):
        if T_data[i] <= T_input <= T_data[i + 1]:
            T1, T2 = T_data[i], T_data[i + 1]
            c1, c2 = c_data[i], c_data[i + 1]
            return c1 + (T_input - T1) * (c2 - c1) / (T2 - T1)

    if T_input < T_data[0]:
        return c_data[0]
    elif T_input > T_data[-1]:
        return c_data[-1]

def E_T(t, r_array, T_layer):
    I = Imax / Tmax * t * np.exp(-(t / Tmax - 1))

    sum_integr = sum([sigma_T(T_layer[i+1]) * r_array[i+1] * h for i in range(N)])

    return I / (2 * np.pi * sum_integr)

def u_thomas(steps, T_layer):
    N = steps - 1
    z = np.linspace(0, 1, steps)
    h = z[1] - z[0]
    
    ak = [0.0] * (N+1)
    bk = [0.0] * (N+1)
    ck = [0.0] * (N+1)
    dk = [0.0] * (N+1)
    
    lambda_arr = [1 / k_T(t) for t in T_layer]
    p_arr = [3 * k_T(t) for t in T_layer]
    f_arr = [3 * k_T(t) * Up_T(t) for t in T_layer]
    kappa_arr = [2 * (lambda_arr[i] * lambda_arr[i + 1]) / (lambda_arr[i] + lambda_arr[i + 1]) for i in range(N)]

    z_halfs = [(z[i] + z[i+1]) / 2 for i in range(N)]
    for i in range(1, N):
        V = (z_halfs[i] ** 2 - z_halfs[i - 1] ** 2) / 2
        
        ak[i] = z_halfs[i - 1] * kappa_arr[i-1] / (R ** 2 * h)
        ck[i] = z_halfs[i] * kappa_arr[i] / (R ** 2 * h)
        bk[i] = ak[i] + ck[i] + p_arr[i] * V
        dk[i] = f_arr[i] * V

    # Прямой ход
    alpha = [0.0] * (N+1)
    beta = [0.0] * (N+1)

    alpha[1] = 1
    beta[1] = 0
    for i in range(1, N):
        denom = bk[i] - ak[i] * alpha[i]
        alpha[i+1] = ck[i] / denom
        beta[i+1] = (ak[i] * beta[i] + dk[i]) / denom

    # Обратный ход
    u = [0.0] * (N+1)
    
    Mn = (z_halfs[N-1] * kappa_arr[N-1]) / (R ** 2 * h)
    kN = - (z[N] * 3 * 0.39/ R + (z_halfs[N-1] * kappa_arr[N-1]) / (R ** 2 * h) + p_arr[N] * z[N] * h / 2)
    pN = -f_arr[N] * z[N] * h / 2
    u[N] = (pN - Mn * beta[N]) / (Mn * alpha[N] + kN)
    
    for i in range(N-1, -1, -1):
        u[i] = alpha[i+1] * u[i+1] + beta[i+1]

    return u

def T_layer(T_mesh, r_arr, t_arr, layer):    
    print(f"{layer=}")
    N = len(T_mesh[layer]) - 1
    
    a = [0.0] * (N+1)
    b = [0.0] * (N+1)
    d = [0.0] * (N+1)
    f = [0.0] * (N+1)
    alpha = [0.0] * (N+1)
    beta = [0.0] * (N+1)
    alpha[1] = 1
    beta[1] = 0 
    Tnew = [0.0] * (N+1)
    
    Tprev = T_mesh[layer - 1].copy()
    Tprev_const = T_mesh[layer - 1].copy()
    t = t_arr[layer]

    r_halfs = [(r_arr[i] + r_arr[i+1]) / 2 for i in range(N)]
    while True:
        
        kappa_array = [(lambda_T(Tprev[i]) + lambda_T(Tprev[i + 1])) / 2 for i in range(N)]
        u = u_thomas(N + 1, Tprev)
        q_arr = [c * k_T(Tprev[i]) * (Up_T(Tprev[i]) - u[i]) for i in range(N)]
        E = E_T(t, r_arr, Tprev)
        f_arr = [sigma_T(Tprev[i]) * (E ** 2) - q_arr[i] for i in range(N)]

        for i in range(1, N):
            a[i] = -r_halfs[i - 1] * kappa_array[i - 1] * koef
            d[i] = -r_halfs[i] * kappa_array[i] * koef
            b[i] = a[i] + d[i] - c_T(Tprev[i]) * r_arr[i] * h
            f[i] = -(f_arr[i] * tau + c_T(Tprev[i]) * Tprev_const[i]) * r_arr[i] * h
            
        for i in range(1, N):
            denom = b[i] - a[i] * alpha[i]
            alpha[i+1] = d[i] / denom
            beta[i+1] = (a[i] * beta[i] + f[i]) / denom

        Tnew[N] = Tw

        for i in range(N-1, -1, -1):
            Tnew[i] = alpha[i+1] * Tnew[i+1] + beta[i+1]

        exit = True
        for i in range(N+1):
            rel_error = abs((Tnew[i] - Tprev[i]) / Tprev[i])
            if rel_error > eps:
                print(f"Не сходится: {rel_error=}")
                Tprev = Tnew.copy()
                exit = False
                break

        if exit:
            return Tnew

def plot_results(N, M, T_mesh, r_arr, t_arr):  
    fig = plt.figure(figsize=(15, 6))
    
    # 2D график
    ax1 = fig.add_subplot(121)
    step = max(1, (M+1) // 100)
    slices = range(0, M+1, step)

    for i in slices:
        ax1.plot(r_arr, T_mesh[i, :], label=f't = {t_arr[i]:.2e}')

    ax1.set_xlabel('Радиус r')
    ax1.set_ylabel('Температура T')
    ax1.set_title("Распределение температуры (2D)")
    ax1.grid(True)

    # 3D график
    ax2 = fig.add_subplot(122, projection='3d')
    R_grid, T_grid = np.meshgrid(r_arr, t_arr)
    Z = T_mesh

    surf = ax2.plot_surface(R_grid, T_grid, Z, cmap='viridis', edgecolor='none', alpha=0.9)
    fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10, label='Температура')

    ax2.set_xlabel('Радиус r')
    ax2.set_ylabel('Время t')
    ax2.set_zlabel('Температура T')
    ax2.set_title("Распределение температуры (3D)")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    t_start = time.time()
    T_mesh = np.zeros((M+1, N+1))
    r_arr = np.linspace(0, R, N+1)
    t_arr = np.linspace(0, Tmax, M+1)

    for (i, r) in enumerate(r_arr):
        T_mesh[0][i] = T(r)
    
    for i in range(1, M+1):
        T_mesh[i] = T_layer(T_mesh, r_arr, t_arr, i)
    t_end = time.time()
    
    max_idx = np.argmax(T_mesh)
    i_max, j_max = np.unravel_index(max_idx, T_mesh.shape)

    max_T = T_mesh[i_max, j_max]
    max_t = t_arr[i_max]
    max_r = r_arr[j_max]

    print(f"Максимальная температура: {max_T:.2f} K")
    # print(f"Достигается при: r = {max_r:.2e} см, t = {max_t:.2e} с")
    print(f"Time taken: {t_end - t_start} seconds")
    
    plot_results(N, M, T_mesh, r_arr, t_arr)
