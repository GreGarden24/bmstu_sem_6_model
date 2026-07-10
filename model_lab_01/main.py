import numpy as np
from matplotlib import pyplot as plt
import sympy as sp

def calc_picar(n):
    x = sp.symbols('x')
    u0 = 0
    approximations = [sp.sympify(u0)]

    for _ in range(n):
        integrand = x + approximations[-1]**3
        next_approx = sp.integrate(integrand.subs(x, sp.Symbol('t')), (sp.Symbol('t'), 0, x))
        approximations.append(next_approx)

    return sp.lambdify(x, approximations[n], 'numpy')


def task_01():
    min_x, max_x, dots = 0.01, 20, 100
    step = (max_x - min_x) / dots
    x = np.linspace(min_x, max_x, dots)
    tailor = np.empty_like(x)
    euler_u = np.empty_like(x)
    euler_u1 = np.empty_like(x)

    euler_u[0] = 1
    euler_u1[0] = -1/2

    for i in range(len(x)):
        tailor[i] = (1 - 1/2     * x[i]
                       + 1/24    * x[i]**2
                       - 1/720   * x[i]**3
                       + 1/40320 * x[i]**4)

        if i != 0:
            euler_u1[i] = euler_u1[i - 1] + step * (- (2 * euler_u1[i - 1] + euler_u[i - 1]) 
                                                              / (4 * x[i - 1]))
            euler_u[i] = euler_u[i - 1] + step * euler_u1[i - 1]

    plt.plot(x, tailor, '-o', markersize=3, label='Разложение Тэйлора')
    plt.plot(x, euler_u, '-s', markersize=2, label='Метод Эйлера')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def task_02():
    min_y, max_y, dots = -2, 2, 100
    y = np.linspace(min_y, max_y, dots)
    picar_x1 = np.empty_like(y)
    picar_x2 = np.empty_like(y)
    picar_x3 = np.empty_like(y)
    picar_x4 = np.empty_like(y)
    x = np.empty_like(y)

    for i in range(len(x)):
        x[i]         = - 1/2  * (y[i] ** 2 + 1) + np.exp(y[i] ** 2)

        picar_x1[i] = 1/2 + (y[i] ** 2) / 2 + (y[i] ** 4) / 4
        picar_x2[i] = 1/2 + (y[i] ** 2) / 2 + (y[i] ** 4) / 2 + (y[i] ** 6) / 12
        picar_x3[i] = 1/2 + (y[i] ** 2) / 2 + (y[i] ** 4) / 2 + (y[i] ** 6) / 6 + (y[i] ** 8) / 48
        picar_x4[i] = 1/2 + (y[i] ** 2) / 2 + (y[i] ** 4) / 2 + (y[i] ** 6) / 6 + (y[i] ** 8) / 24 + (y[i] ** 10) / 240

    plt.plot(x, y, '-o', markersize=3, label='Аналитический')
    plt.plot(picar_x1, y, '-s', markersize=2, label='1-е приближение')
    plt.plot(picar_x2, y, '-x', markersize=2, label='2-е приближение')
    plt.plot(picar_x3, y, '-*', markersize=2, label='3-е приближение')
    plt.plot(picar_x4, y, '-v', markersize=2, label='4-е приближение')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def task_03():
    min_x, max_x, dots = 0, 2, 5000
    step = (max_x - min_x) / dots
    x = np.linspace(min_x, max_x, dots)
    picar_y1 = np.empty_like(x)
    picar_y2 = np.empty_like(x)
    picar_y3 = np.empty_like(x)
    picar_y4 = np.empty_like(x)
    euler_y = np.empty_like(x)
    euler_y[0] = 0

    cut_i = dots
    eps = 10

    for i in range(1, len(x)):
        tmp = euler_y[i - 1] + step * (x[i - 1] + euler_y[i - 1] ** 3)
        
        if tmp - euler_y[i - 1] > eps:
            cut_i = i
            print(f"Приблизительная точка разрыва = {x[i - 1]:.5f}")
            break
        
        euler_y[i] = tmp
    
    picar3 = calc_picar(3)
    picar4 = calc_picar(4)
    for i in range(len(x)):
        if i <= cut_i:
            picar_y1[i] = (x[i] ** 2) / 2
            picar_y2[i] = (x[i] ** 2) / 2 + (x[i] ** 7) / 56
            picar_y3[i] = picar3(x[i])
            picar_y4[i] = picar4(x[i])
        else:
            break



    print(f'|   x   | picar1 | picar2 | picar3 | picar4 |  euler  |')
    print("-------------------------------------------------------")

    for i in range(0, cut_i, 200):
        print(f'| {x[i]:.3f} | {picar_y1[i]:.4f} | {picar_y2[i]:.4f} | {picar_y3[i]:.4f} '
              f'| {picar_y4[i]:.4f} | {euler_y[i]:.5f} |')
    

    epsilon = 1e-4
    for i in range(cut_i):
        if abs(picar_y1[i] - picar_y2[i]) > epsilon:
            print("Граница применимости 1-го приближения: x =", float(x[i]))
            break

    for i in range(cut_i):
        if abs(picar_y2[i] - picar_y3[i]) > epsilon:
            print("Граница применимости 2-го приближения: x =", float(x[i]))
            break

    for i in range(cut_i):
        if abs(picar_y3[i] - picar_y4[i]) > epsilon:
            print("Граница применимости 3-го приближения: x =", float(x[i]))
            break

    print("Граница применимости 1-го приближения: x =", float(x[cut_i - 1]))


    plt.axvline(x[cut_i - 1], color='r', linestyle='--')
    plt.plot(x[:cut_i-50], euler_y[:cut_i-50],   '-o', markersize=1, label='Метод Эйлера')
    plt.plot(x[:cut_i], picar_y1[:cut_i], '-x', markersize=1, label='1-е приближение')
    plt.plot(x[:cut_i], picar_y2[:cut_i], '-s', markersize=1, label='2-е приближение')
    plt.plot(x[:cut_i], picar_y3[:cut_i], '-+', markersize=1, label='3-е приближение')
    plt.plot(x[:cut_i], picar_y4[:cut_i], '-v', markersize=1, label='4-е приближение')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    task_01()
    task_02()
    task_03()