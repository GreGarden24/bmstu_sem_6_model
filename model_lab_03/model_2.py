import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext

getcontext().prec = 50

# Константы
R = 0.35 
c = 3e10  
Tw = 2000  
T0 = 1e4  
p = 4     

T_data = np.array([2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000])

k_data_1 = np.array([8.200E-03, 2.768E-02, 6.560E-02, 1.281E-01, 2.214E-01, 
                     3.516E-01, 5.248E-01, 7.472E-01, 1.025E+00])

k_data_2 = np.array([1.600E+01, 5.400E+01, 1.280E+02, 2.500E+02, 4.320E+02,
                     6.860E+02, 1.024E+03, 1.458E+03, 2.000E+03])

def T(r):
    """Температурное поле в цилиндре"""
    r = float(r)
    return (Tw - T0) * (r/R)**p + T0

def Up(r):
    """Функция Планка"""
    r = float(r)
    T_val = T(r)
    return 3.084e-4 / (np.exp(4.799e4/T_val) - 1)

def interpolate_k(T_val, var=1):
    """Линейная интерполяция коэффициента поглощения"""
    xi = np.log(T_data)
    if var == 1:
        eta = np.log(k_data_1)
    elif var == 2:   
        eta = np.log(k_data_2)
        
    x = np.log(T_val)
    
    idx = np.searchsorted(xi, x)
    if idx == 0:
        return np.exp(eta[0])
    if idx == len(xi):
        return np.exp(eta[-1])
    
    x0, x1 = xi[idx-1], xi[idx]
    y0, y1 = eta[idx-1], eta[idx]
    return np.exp(y0 + (x - x0) * (y1 - y0) / (x1 - x0))

def f1(r, u, F, var=1):
    """Правая часть первого уравнения системы"""
    return Decimal(str(-3.0 * interpolate_k(T(r), var) / c)) * F

def f2(r, u, F, var=1):
    """Правая часть второго уравнения системы"""
    if r <= 1e-10:
        return Decimal(str(c * interpolate_k(T(r), var))) * (Decimal(str(Up(r))) - u) / Decimal(str(2))
    return Decimal(str(c * interpolate_k(T(r), var))) * (Decimal(str(Up(r))) - u) - F / r

def rk4_step(r, u, F, h, f1, f2, var=1):
    """Один шаг метода Рунге-Кутты 4-го порядка"""
    k1u = h * f1(r, u, F, var)
    k1F = h * f2(r, u, F, var)
    
    k2u = h * f1(r + h/2, u + k1u/2, F + k1F/2, var)
    k2F = h * f2(r + h/2, u + k1u/2, F + k1F/2, var)
    
    k3u = h * f1(r + h/2, u + k2u/2, F + k2F/2, var)
    k3F = h * f2(r + h/2, u + k2u/2, F + k2F/2, var)
    
    k4u = h * f1(r + h, u + k3u, F + k3F, var)
    k4F = h * f2(r + h, u + k3u, F + k3F, var)
    
    u_new = u + (k1u + 2*k2u + 2*k3u + k4u) / 6
    F_new = F + (k1F + 2*k2F + 2*k3F + k4F) / 6
    
    return u_new, F_new

def rk2_step(r, u, F, h, f1, f2, var=1):
    """Один шаг метода Рунге-Кутты 2-го порядка"""
    k1u = h * f1(r, u, F, var)
    k1F = h * f2(r, u, F, var)
    
    k2u = h * f1(r + h, u + k1u, F + k1F, var)
    k2F = h * f2(r + h, u + k1u, F + k1F, var)
    
    u_new = u + (k1u + k2u) / 2
    F_new = F + (k1F + k2F) / 2
    
    return u_new, F_new

def solve_system(X, h=1e-4, var=1):
    """Решение системы методом Рунге-Кутты с начальным условием U(0) = X*Up(0)"""
    h = Decimal(str(h))
    r = Decimal(str(0))
    u = X * Decimal(str(Up(0)))
    F = Decimal(str(0))

    r_values = np.array([r])
    u_values = np.array([u])
    F_values = np.array([F])
    
    while r < R:
        u, F = rk4_step(r, u, F, h, f1, f2, var)
        r += h
        r_values = np.append(r_values, r)
        u_values = np.append(u_values, u)
        F_values = np.append(F_values, F)
    
    return r_values, u_values, F_values

def adjust_precision(n):
    current_prec = getcontext().prec
    getcontext().prec = current_prec + n

def bisection(left, right, tol, var=1):
    """Метод бисекции для поиска корня"""
    left = Decimal(str(left))
    right = Decimal(str(right))
    tol = Decimal(str(tol))
    
    def objective(X):
        _, u_vals, F_vals = solve_system(X, var=var)
        desired_value = Decimal(str(0.39 * c)) * u_vals[-1]
        return F_vals[-1] - desired_value, desired_value
    
    mid = (left + right) / Decimal('2')
    old_mid = None
    mid_obj, desired_value = objective(mid)
    iters = 0
    
    while abs(mid_obj) / abs(desired_value) > tol:
        mid_obj, desired_value = objective(mid)
        if old_mid is not None and mid_obj == old_mid:
            print("Заданная точность не достигнута, расширение точности X на 10 разрядов")
            adjust_precision(10)

        iters += 1
        if mid_obj < 0:
            right = mid
        else:
            left = mid
        mid = (left + right) / Decimal('2')

        old_mid = mid_obj

        print(f"Знаков = {getcontext().prec}, X = {mid}, невязка = {abs(mid_obj) / desired_value}, итераций = {iters}")
        if iters > 1000:
            print("Превышено допустимое количество итераций")
            break
    
    return mid


def plot_solution(var=1):
    """Построение графиков решения"""
    X_opt = bisection(0.0, 1.0, tol=1e-5, var=var)
    print(f"X = {X_opt}")
    
    r_vals, u_vals, F_vals = solve_system(X_opt, var=var)
    
    up_vals = [Up(r) for r in r_vals]
    k_vals = [interpolate_k(T(r), var) for r in r_vals]
    
    plt.figure(figsize=(10, 8))
    plt.suptitle(f'Графики для {var}-го варианта')
    
    plt.subplot(2, 2, 1)
    plt.plot(r_vals, u_vals, 'b-', label='u(r)')
    plt.plot(r_vals, up_vals, 'r-', label='up(r)')
    plt.xlabel('r')
    plt.title('Функция up(r) и u(r)')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(r_vals, u_vals, 'b-', label='u(r)')
    plt.xlabel('r')
    plt.ylabel('u')
    plt.title('Функция u(r)')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 2, 3)
    plt.plot(r_vals, F_vals, 'g-', label='F(r)')
    plt.xlabel('r')
    plt.ylabel('F')
    plt.title('Функция F(r)')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.plot(r_vals, k_vals, 'm-', label='k(r)')
    plt.xlabel('r')
    plt.ylabel('k')
    plt.title('Коэффициент поглощения k(r)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_solution(var=1)