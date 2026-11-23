from scipy.integrate import solve_ivp
from scipy.fft import fft, fftfreq
import numpy as np
import matplotlib.pyplot as plt
import statistics

def system(t, y, beta, i, l, omega_res):
    phi1, psi1, phi2, psi2 = y  
    dphi1dt = psi1
    dphi2dt = psi2
    dpsi1dt = (i - psi1 - np.sin(phi1) - (phi1-phi2)/l)/beta
    dpsi2dt = omega_res*(phi1 - phi2)
    return [dphi1dt, dpsi1dt, dphi2dt, dpsi2dt]


I_crit = 50e-6 # Амперы
R_J = 0.15 #омы
F_0 = 2.06783e-15
l = 1.0
omega_res = 0.5
beta = 2
y0 = [0.0, 0.0, 0.0, 0.0]  
t_end = 1000
t_span = (0, t_end)  
t_eval = np.linspace(*t_span, 1000)  
dt = (t_eval[1] - t_eval[0])*F_0/(R_J*I_crit*2*np.pi)

# Расчеты
i_max = 3
current_values_up = np.arange(0, i_max+0.01, 0.01)  
current_values_down = np.arange(i_max, -0.01, -0.01)
current_values_up_razmern = current_values_up*I_crit*(10**6)

# Инициализация массивов
average_voltage_up = []
average_voltage_down = []
P_up_transformed = []

for i in current_values_up:
    sol = solve_ivp(system, t_span, y0, args=(beta, i, l, omega_res), t_eval=t_eval, method='RK45')
    y0 = [sol.y[0][-1], sol.y[1][-1], sol.y[2][-1], sol.y[3][-1]]
    P_up = (I_crit * np.sin(sol.y[0]) * sol.y[1]) * F_0/(R_J*I_crit*2*np.pi)
    
    n_t = len(t_eval)
    P_freq = fft(P_up)
    freq = fftfreq(n_t, dt)[:n_t//2]  
    P_amplitude = np.abs(P_freq[:len(freq)])
    P_up_transformed.append(P_amplitude)
    average_voltage_up.append(statistics.mean(sol.y[1]))

P_up_transformed = np.array(P_up_transformed).T

for i in current_values_down:
    sol = solve_ivp(system, t_span, y0, args=(beta, i, l, omega_res), t_eval=t_eval, method='RK45')
    y0 = [sol.y[0][-1], sol.y[1][-1], sol.y[2][-1], sol.y[3][-1]]
    average_voltage_down.append(statistics.mean(sol.y[1]))

# Создаем фигуру с двумя subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 12))

# Тепловая карта
im = ax1.pcolormesh(current_values_up_razmern, freq/(1e9), P_up_transformed, 
                   shading='auto', cmap='viridis')
fig.colorbar(im, ax=ax1, label='FFT amplitude (arbitrary units)')
ax1.set_xlabel('Current Bias, μA')
ax1.set_ylabel('Frequency (GHz)')


ax2.plot(current_values_up*I_crit*1e6, np.array(average_voltage_up)*I_crit*R_J*1e3, 
         '-', label='Up')
ax2.plot(current_values_down*I_crit*1e6, np.array(average_voltage_down)*I_crit*R_J*1e3, 
         '-', label='Down')
ax2.set_xlabel('Current (μA)')
ax2.set_ylabel('Voltage (mV)')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()