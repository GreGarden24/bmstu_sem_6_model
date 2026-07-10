import numpy as np
import matplotlib.pyplot as plt

def u_galerkin(steps):
    x = np.linspace(0, 1, steps)
    return (x +
            2331/34724 * (x**2 - 2*x) -
            28/8681  * (x**3 - 3*x) +
            1316/8681 * (x**4 - 4*x))

def u_thomas(steps):
    N = steps - 1
    x = np.linspace(0, 1, steps)
    h = 1 / N
    
    a = np.zeros(N+1)
    b = np.zeros(N+1)
    c = np.zeros(N+1)
    d = np.zeros(N+1)

    for i in range(1, N):
        xi = x[i]
        a[i] = 1 + xi * h
        b[i] = -2 + 2 * h**2
        c[i] = 1 - xi * h
        d[i] = xi * h**2
    
    a[N] = -1
    b[N] = 1
    c[N] = 0
    d[N] = h
    
    # Прямой ход
    alpha = np.zeros(N+1)
    beta = np.zeros(N+1)

    alpha[1] = -c[1] / b[1]
    beta[1] = d[1] / b[1]
    for i in range(2, N+1):
        denom = b[i] + a[i] * alpha[i-1]
        alpha[i] = -c[i] / denom
        beta[i] = (d[i] - a[i] * beta[i-1]) / denom

    # Обратный ход
    u = np.zeros(N+1)
    u[N] = beta[N]
    for i in range(N-1, 0, -1):
        u[i] = alpha[i] * u[i+1] + beta[i]
    
    return u

def plot_u(steps):
    x = np.linspace(0, 1, steps)
    y_galerkin = u_galerkin(steps)
    y_thomas = u_thomas(steps)
    rel_error = np.abs((np.array(y_thomas) - np.array(y_galerkin)) / y_thomas)
    
    dx = x[-1] - x[-2]
    
    dy_galerkin = y_galerkin[-1] - y_galerkin[-2]
    angle_galerkin = np.arctan(dy_galerkin/dx) * 180/np.pi
    
    dy_thomas = y_thomas[-1] - y_thomas[-2]
    angle_thomas = np.arctan(dy_thomas/dx) * 180/np.pi
    
    print(f"Угол наклона для метода Галеркина: {angle_galerkin:.2f}°")
    print(f"Угол наклона для разностной схемы: {angle_thomas:.2f}°")
    
    # Создаем два подграфика
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Верхний график - решения
    ax1.plot(x, y_galerkin, label='Метод Галеркина')
    ax1.plot(x, y_thomas, label='Разностная схема')
    ax1.set_xlabel('x')
    ax1.set_ylabel('u(x)')
    ax1.set_title('График функции u(x)')
    ax1.grid(True)
    ax1.legend()
    
    # Нижний график - погрешность
    ax2.plot(x, rel_error, 'r-', label='Относительная погрешность')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Относительная погрешность')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_u(steps=100)
