import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, root_mean_squared_error, mean_squared_error

"""### **Curve fitting for romulus isotherm data**"""

df = pd.read_csv ('Romulus.csv')
print (df)
#Pressure, P, in Pa and Adsorption capacity, q, in mol/kg

x1 = df['P1']
y1 = df['q1']
x2 = df['P2'][:7]
y2 = df['q2'][:7]

plt.plot(x1/100000, y1, label='Nitrogen Data')
plt.xlabel('Pressure (Bar)')
plt.ylabel('Adsorption capacity (mol/kg)')
plt.legend()
plt.show()

plt.plot(x2/100000, y2, label='Oxygen Data')
plt.xlabel('Pressure (Bar)')
plt.ylabel('Adsorption capacity (mol/kg)')
plt.legend()
plt.show()

#Linear isotherm for nitrogen
def lin_N2(x, H_n2):
  P = x
  return H_n2*P

#Linear isotherm for oxygen
def lin_O2(x, H_o2):
  P = x
  return H_o2*P

#Langmuir isotherm for nitrogen
def langmuir_N2(x, N, k):
  P = x
  return (P*N*k)/(1+k*P)

#Langmuir isotherm for Oxygen
def langmuir_O2(x, N, k):
  P = x
  return (P*N*k)/(1+k*P)

#Nitrogen Henry constant, regression
H_n2, pcov1 = curve_fit(lin_N2, x1, y1)
print(H_n2) #mol/(kg*Pa)

q1_model = lin_N2(x1, H_n2)
r2_Hn2 = r2_score(y1, q1_model)
mse_Hn2 = mean_squared_error(y1, q1_model)
print(r2_Hn2)
print(mse_Hn2)

#Oxygen Henry constant, regression
popt1, pcov1 = curve_fit(lin_O2, x2, y2)
print(popt1) #mol/(kg*Pa)

q2_model = lin_O2(x2, popt1)
r2_Ho2 = r2_score(y2, q2_model)
mse_Ho2 = mean_squared_error(y2, q2_model)
print(r2_Ho2)
print(mse_Ho2)

#Nitrogen Langmuir constants, regression
n2_langmuir_constants, pcov1 = curve_fit(langmuir_N2, x1, y1, bounds=(0,np.inf))
print(n2_langmuir_constants) #mol/kg , 1/Pa
perr = np.sqrt(np.diag(pcov1))
print(perr)

q3_model = langmuir_N2(x1, n2_langmuir_constants[0], n2_langmuir_constants[1])
r2_Ln2 = r2_score(y1, q3_model)
mse_Ln2 = mean_squared_error(y1, q3_model)
rmse_Ln2 = root_mean_squared_error(y1, q3_model)
print(r2_Ln2)
print(mse_Ln2)
print(rmse_Ln2)

#Oxygen Langmuir constants, regression
o2_langmuir_constants, pcov1 = curve_fit(langmuir_O2, x2, y2, bounds=(0,np.inf))
print(o2_langmuir_constants) #mol/kg , 1/Pa
perr2 = np.sqrt(np.diag(pcov1))
print(perr2)

q4_model = langmuir_N2(x2, o2_langmuir_constants[0], o2_langmuir_constants[1])
r2_LnO2 = r2_score(y2, q4_model)
mse_LO2 = mean_squared_error(y2, q4_model)
rmse_LO2 = root_mean_squared_error(y2, q4_model)
print(r2_LnO2)
print(mse_LO2)
print(rmse_LO2)

def extended_langmuir(x, N_1, N_2, k_1, k_2):
  P1 = x[0]
  P2 = x[1]
  return (P1*N_1*k_1)/(1+(k_1*P1) + (k_2*P2))

selectivity = (n2_langmuir_constants[0]*n2_langmuir_constants[1])/(o2_langmuir_constants[0]*o2_langmuir_constants[1])
print(selectivity)

"""### **Solve Dynamic Data**"""

column_length = 0.32 #metres
bed_porosity = 0.32
adsorbent_density = 990 #kg/m3
particle_radius = 0.001 #metres
tortuosity = 3
molecular_diffusivity = 7.481e-5 #m2/s
R = 8.314 #(m3*Pa)/(mol*k)
T = 303 #Kelvin
P = 100000 #Pa
superficial_velocity = 4.864e-3 #m/s

spacing = 0.005
z = np.arange(0, (column_length+spacing), spacing)
array_length = len(z)
feed_y_N2 = 1
feed_y_O2 = 0
initial_y_N2 = np.zeros(array_length)
initial_q_N2 = np.zeros(array_length)
q_O2 = extended_langmuir([P,0], o2_langmuir_constants[0], n2_langmuir_constants[0], o2_langmuir_constants[1], n2_langmuir_constants[1])
initial_q_O2 = np.zeros(array_length) + q_O2
initial_conditions = np.concatenate((initial_y_N2, initial_q_N2, initial_q_O2))

def fixed_bed(t, j):
  y_N2 = j[0:array_length]
  y_O2 = 1-y_N2
  q_N2= j[array_length:2*array_length]
  q_O2 = j[2*array_length:3*array_length]

  P_N2 = P*y_N2
  P_O2 = P*y_O2
  x1 = [P_N2, P_O2]
  x2 = [P_O2, P_N2]

  interstitial_velocity = superficial_velocity / bed_porosity
  v = np.zeros(array_length)
  v[0]=interstitial_velocity

  D_L = 0.7 * molecular_diffusivity + interstitial_velocity * particle_radius

  q_N2_model = extended_langmuir(x1, n2_langmuir_constants[0], o2_langmuir_constants[0], n2_langmuir_constants[1], o2_langmuir_constants[1])
  q_O2_model = extended_langmuir(x2, o2_langmuir_constants[0], n2_langmuir_constants[0], o2_langmuir_constants[1], n2_langmuir_constants[1])

  k = (15*molecular_diffusivity/tortuosity)/particle_radius**2
  dqdt_N2 = k*(q_N2_model - q_N2)
  dqdt_O2 = k*(q_O2_model - q_O2)


  dvdz= np.zeros(array_length)
  dvdz = -(R*T/P) * (adsorbent_density*(1-bed_porosity)/bed_porosity) * (dqdt_N2 + dqdt_O2)
  for i in range(1, array_length):
    v[i] = v[i-1] +  0.5 * (dvdz[i-1] + dvdz[i]) * spacing

  dydz_N2 = np.zeros(array_length)


  for i in range(array_length):
    if i == 0:
      dydz_N2[i] = (y_N2[i] - feed_y_N2)/(D_L/interstitial_velocity)

    elif i==array_length-1:
      dydz_N2[i] = dydz_N2[i-1]

    else:
      dydz_N2[i] = (y_N2[i]-y_N2[i-1])/spacing


  d2ydz2_N2 = np.zeros(array_length)
  for i in range(1,array_length-1):
    d2ydz2_N2[i] = (y_N2[i+1]-2*y_N2[i] + y_N2[i-1])/spacing**2


  dydt_N2 = D_L*d2ydz2_N2 - v * dydz_N2 - y_N2 * dvdz - (R*T/P) * (adsorbent_density*(1-bed_porosity)/bed_porosity)*dqdt_N2


  return np.concatenate(( dydt_N2, dqdt_N2, dqdt_O2))

sol = solve_ivp(fixed_bed,t_span=[0,1200], y0=initial_conditions,method= 'Radau', t_eval=np.linspace(0,1200,1201))

plt.plot(z, sol.y[0:array_length]/feed_y_N2)
plt.ylabel('y/y_F')
plt.xlabel('z (m)')
plt.title('Nitrogen')

plt.plot(sol.t, sol.y[array_length-1]/feed_y_N2)
plt.ylabel('$y/y_f$', fontsize=14)
plt.xlabel('t (s)', fontsize=14)
plt.xlim(800, 1100)
plt.title('Figure 1: Romulus Nitrogen Breakthrough Curve', fontsize=14)
plt.tick_params(axis='both', which='major', labelsize=12.5)
plt.show()

# Results table exit
y_N2_exit = sol.y[array_length - 1, :]
y_O2_exit = 1-y_N2_exit
sum_y = y_N2_exit + y_O2_exit
q_N2_exit = sol.y[2 * array_length - 1, :]
q_O2_exit = sol.y[3 * array_length - 1, :]
N2_ratio = y_N2_exit/feed_y_N2

results_df = pd.DataFrame({'time': sol.t, 'y_N2': y_N2_exit, 'y_O2': y_O2_exit, 'sum_y':sum_y, 'q_N2': q_N2_exit, 'q_O2': q_O2_exit, 'N2_ratio' : N2_ratio})
results_df

tb = np.interp(0.05, results_df['N2_ratio'], results_df['time'])
te = np.interp(0.95, results_df['N2_ratio'], results_df['time'])


df2 = results_df[results_df['time'] <= te]
ts = np.trapezoid(1 - df2['N2_ratio'],df2['time'] )

print(f"Breakthrough time (tb at 0.05): {tb:.3f} s")
print(f"Exhaustion time (te at 0.95): {te:.3f} s")
print(f"Stoichiometric time (ts): {ts:.3f} s")

"""### Equilibrium Theory"""

interstitial_velocity = superficial_velocity / bed_porosity
dqdy_N2 = (langmuir_N2(100000, n2_langmuir_constants[0], n2_langmuir_constants[1]))/feed_y_N2
wave_velocity = interstitial_velocity/(1+(R*T*adsorbent_density*(1-bed_porosity)*dqdy_N2)/(P*bed_porosity))
t_eqt = column_length / wave_velocity
print(t_eqt)

LUB = wave_velocity*(ts-tb)
print(LUB)
MTZ = LUB*2
print(MTZ)
utilisation = 100*(column_length-LUB)/column_length
print(utilisation)

import numpy as np
import pandas as pd

# Total concentration (mol/m3) using Ideal Gas Law: C = P / (R * T)
C_tot = P / (R * T)

# We need the velocity at the exit (z = L, i.e., index array_length - 1) as a function of time.
# Since we didn't save the velocity profile v(t) in results_df, we can reconstruct it for each time point
# in the solution, or compute it from the saved dqdt terms.
# Let's reconstruct v_exit(t) for all time steps in sol.t

v_exit_list = []

for tidx in range(len(sol.t)):
    # Extract states at time index tidx
    y_N2_t = sol.y[0:array_length, tidx]
    q_N2_t = sol.y[array_length:2*array_length, tidx]
    q_O2_t = sol.y[2*array_length:3*array_length, tidx]

    # Recompute dqdt
    P_N2 = P * y_N2_t
    P_O2 = P * (1.0 - y_N2_t)

    q_N2_model = extended_langmuir([P_N2, P_O2], n2_langmuir_constants[0], o2_langmuir_constants[0], n2_langmuir_constants[1], o2_langmuir_constants[1])
    q_O2_model = extended_langmuir([P_O2, P_N2], o2_langmuir_constants[0], n2_langmuir_constants[0], o2_langmuir_constants[1], n2_langmuir_constants[1])

    k_rate = (15 * molecular_diffusivity / tortuosity) / particle_radius**2
    dqdt_N2 = k_rate * (q_N2_model - q_N2_t)
    dqdt_O2 = k_rate * (q_O2_model - q_O2_t)

    # Velocity profile calculation along z
    v_t = np.zeros(array_length)
    v_t[0] = superficial_velocity / bed_porosity
    dvdz = -(R * T / P) * (adsorbent_density * (1.0 - bed_porosity) / bed_porosity) * (dqdt_N2 + dqdt_O2)

    for i in range(1, array_length):
        v_t[i] = v_t[i-1] + 0.5 * (dvdz[i-1] + dvdz[i]) * spacing

    v_exit_list.append(v_t[-1])

v_exit_arr = np.array(v_exit_list)

# Interstitial velocity * porosity gives superficial velocity at exit: u_exit = v_exit * bed_porosity
# Molar flux of O2 at exit (mol/(m2*s)) = C_tot * u_exit * y_O2_exit = C_tot * (v_exit * bed_porosity) * y_O2_exit
flux_O2_exit = C_tot * (v_exit_arr * bed_porosity) * results_df['y_O2'].values

# Integrate flux from t = 0 to t = tb
# We filter data points where time <= tb
t_mask = results_df['time'] <= tb
t_integration = results_df['time'][t_mask].values
flux_integration = flux_O2_exit[t_mask]

# Cumulative oxygen output in mol/m2
O2_output_breakthrough = np.trapezoid(flux_integration, t_integration)
print(f"Oxygen output at breakthrough time ({tb:.3f} s): {O2_output_breakthrough:.3f} mol/m-2")

