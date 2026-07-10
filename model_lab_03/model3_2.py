import numpy as np
import matplotlib.pyplot as plt
from model_2 import T, Up, solve_system, bisection
from decimal import Decimal
global var

R = 0.35 
c = 2.99792458e10  
Tw = 2000  
T0 = 1e4  
p = 4     

T_data = np.array([2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000])

k_data_1 = np.array([8.200E-03, 2.768E-02, 6.560E-02, 1.281E-01, 2.214E-01, 
                     3.516E-01, 5.248E-01, 7.472E-01, 1.025E+00])

k_data_2 = np.array([1.600E+01, 5.400E+01, 1.280E+02, 2.500E+02, 4.320E+02,
                     6.860E+02, 1.024E+03, 1.458E+03, 2.000E+03])

def k(r):
    xi = np.log(T_data)
    if var == 1:
        eta = np.log(k_data_1)
    elif var == 2:   
        eta = np.log(k_data_2)
        
    x = np.log(T(r))
    
    idx = np.searchsorted(xi, x)
    if idx == 0:
        return np.exp(eta[0])
    if idx == len(xi):
        return np.exp(eta[-1])
    
    x0, x1 = xi[idx-1], xi[idx]
    y0, y1 = eta[idx-1], eta[idx]
    return np.exp(y0 + (x - x0) * (y1 - y0) / (x1 - x0))



def p_f(r):
    return 3 * k(r)

def f(r):
    return 3 * k(r) * Up(r)

def lambda_f(r):
    return 1 / k(r) 

def kappa(r1, r2):
    return (2 * lambda_f(r1) * lambda_f(r2)) / (lambda_f(r1) + lambda_f(r2))
    
def V(zl, zr):
    return (zr ** 2 - zl ** 2) / 2
    
def u_thomas(steps):
    N = steps - 1
    z = np.linspace(0, 1, steps)
    h = z[1] - z[0]
    
    ak = np.zeros(N+1)
    bk = np.zeros(N+1)
    ck = np.zeros(N+1)
    dk = np.zeros(N+1)
    
    for i in range(1, N):
        zlh = (z[i-1] + z[i]) / 2
        zrh = (z[i] + z[i+1]) / 2
        
        ak[i] = zlh * kappa(z[i-1]*R, z[i]*R) / (R ** 2 * h)
        ck[i] = zrh * kappa(z[i]*R, z[i+1]*R) / (R ** 2 * h)
        bk[i] = ak[i] + ck[i] + p_f(z[i]*R) * V(zlh, zrh)
        dk[i] = f(z[i]*R) * V(zlh, zrh)

    # Прямой ход
    alpha = np.zeros(N+1)
    beta = np.zeros(N+1)

    alpha[1] = 1
    beta[1] = 0
    for i in range(1, N):
        denom = bk[i] - ak[i] * alpha[i]
        alpha[i+1] = ck[i] / denom
        beta[i+1] = (ak[i] * beta[i] + dk[i]) / denom

    # Обратный ход
    u = np.zeros(N+1)
    
    zn = (z[N-1] + z[N]) / 2
    Mn = (zn * kappa(z[N-1]*R, z[N]*R)) / (R ** 2 * h)
    kN = - (z[N] * 3 * 0.39/ R + (zn * kappa(z[N-1]*R, z[N]*R)) / (R ** 2 * h) + p_f(R) * z[N] * h / 2)
    pN = -f(R) * z[N] * h / 2
    u[N] = (pN - Mn * beta[N]) / (Mn * alpha[N] + kN)
    
    for i in range(N-1, -1, -1):
        u[i] = alpha[i + 1] * u[i+1] + beta[i + 1]

    F = np.zeros(N+1)
    
    F[0] = 0
    for i in range(1, N):
        F[i] = - c / (3 * R) * ((u[i + 1] - u[i - 1]) / (2 * h)) * lambda_f(z[i]*R)
    F[N] = 0.39 * c * u[N]

    divF = [c * k(z[i]*R) * (Up(z[i]*R) - u[i]) for i in range(N+1)]

    F_integr = np.zeros(N+1)

    for i in range(1, N + 1):
        F_integr[i] = F_integr[i - 1] + R * ((divF[i - 1] * z[i - 1] + divF[i] * z[i]) / 2) * h

    F_integr = [0] + list(F_integr[1:] / z[1:])

    return u, F, F_integr

def plot_u(steps):
    z = np.linspace(0, 1, steps)
    y, F, F_integr = u_thomas(steps)
    X_opt = Decimal("0.1537611451931297779083251953125")
    # X_opt = bisection(0.0, 1.0, tol=1e-10, var=var)
    r_vals, u_vals, F_vals = solve_system(X_opt, R/steps, var=var)
    
    # Преобразуем Decimal в float для вычисления погрешности
    u_vals_float = np.array([float(u) for u in u_vals])[:steps]
    F_vals_float = np.array([float(F) for F in F_vals])[:steps]
    
    # Вычисляем относительную погрешность
    rel_error_u = np.abs((y - u_vals_float) / y)
    rel_error_F = np.abs((F[1:] - F_vals_float[1:]) / F[1:])
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    ax1.plot(z, y, label='Прогонка')
    ax1.plot((r_vals/Decimal(str(R)))[:steps+1], u_vals[:steps+1], label='Стрельба')
    ax1.set_xlabel('z')
    ax1.set_ylabel('u(z)')
    ax1.grid(True)
    ax1.legend()
    
    ax2.plot(z, F, label='F(z)', color='red', marker='o')
    ax2.plot(z, F_integr, label='F(z) интеграл', color='green')
    ax2.plot((r_vals/Decimal(str(R)))[:steps+1], F_vals[:steps+1], label='F(z) стрельба', color='blue')
    ax2.set_xlabel('z')
    ax2.set_ylabel('F(z)')
    ax2.grid(True)
    ax2.legend()
    
    ax3.plot(z, rel_error_u, label='Отн. погрешность u(z)', color='purple')
    ax3.set_xlabel('z')
    ax3.set_ylabel('Относительная погрешность')
    ax3.grid(True)
    ax3.legend()
    
    ax4.plot(z[12:], rel_error_F[11:], label='Отн. погрешность F(z)', color='orange')
    ax4.set_xlabel('z')
    ax4.set_ylabel('Относительная погрешность')
    ax4.grid(True)
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    var = 1
    plot_u(steps=50)
