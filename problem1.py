import numpy as np 
import matplotlib.pyplot as plt 
from scipy.integrate import solve_ivp 
from scipy.integrate import quad 
from scipy.optimize import newton

from functions import *

from validation import * 




#parameters

"""
Setup parameters here
"""

M = 1 # you can change the M total here. 
G = 1 #gravitational constant

#problem 1 Two Body Problem

#setup initial position and velocity

pos = [1 , 0]
vel = [0, 1.3]

#get orbital parameters for said initial position and velocity
a, e, orbit_type = get_orbital_parameters(pos, vel, G, M)
time_step = 0.05 #setting up time step for numerical analysis

#Plots for the orbital motion of mass


t_end = 6* np.pi  

n_steps = int(t_end / time_step)

euler_positions = [] 
RK4_positions = []

scipy_positions = [] 
scipy_velocities = []
pos_scipy = list(pos)
vel_scipy = list(vel)

euler_velocities = [] 
RK4_velocities = [] 


pos_euler = list(pos)
vel_euler = list(vel)

pos_RK4 = list(pos)
vel_RK4 = list(vel)

pos_euler = list(pos)
vel_euler = list(vel)


for i in range(n_steps): 
    euler_positions.append(pos_euler.copy())
    RK4_positions.append(pos_RK4.copy())
    scipy_positions.append(pos_scipy.copy())



    euler_velocities.append(vel_euler.copy())
    RK4_velocities.append(vel_RK4.copy())
    scipy_velocities.append(vel_scipy.copy())

    pos_euler, vel_euler = euler_twobody(pos_euler, vel_euler, time_step=time_step, G= G, M = M)
    pos_RK4, vel_RK4 = rk4_twobody(pos_RK4, vel_RK4, time_step=time_step, G = G, M = M)
    pos_scipy, vel_scipy =scipymodel(pos_scipy, vel_scipy, time_step=time_step, G=G, M=M)

euler_positions = np.array(euler_positions)
RK4_positions = np.array(RK4_positions)
scipy_positions = np.array(scipy_positions)



#analytical 

analytical_positions = analytical_orbit_conic(a_or_p=a, e = e, orbit_type=orbit_type, num_points = n_steps)

# align so first point matches numeric initial condition
# shift theta0 so that initial analytic x,y matches pos
dx = pos[0] - analytical_positions[0,0]
dy = pos[1] - analytical_positions[0,1]
analytical_positions[:,0] += dx
analytical_positions[:,1] += dy

euler_velocities = np.array(euler_velocities)
RK4_velocities = np.array(RK4_velocities)

energy_euler, maxerror_euler, meanerror_euler = validate_energy_conservation(euler_positions, euler_velocities, method_name='Euler')
energy_RK4, maxerror_RK4, meanerror_RK4 = validate_energy_conservation(RK4_positions, RK4_velocities, method_name='RK4')
energy_scipy, maxerror_scipy, meanerror_scipy = validate_energy_conservation(scipy_positions, scipy_velocities, method_name= 'Scipy')

mom_euler, maxerror_euler_mom, meanerror_euler_mom = validate_angular_momentum_conservation(euler_positions, euler_velocities, method_name='Euler')
mom_RK4, maxerror_RK4_mom, meanerror_RK4_mom = validate_angular_momentum_conservation(RK4_positions, RK4_velocities, method_name='RK4')
mom_scipy, maxerror_scipy_mom, meanerror_scipy_mom = validate_angular_momentum_conservation(scipy_positions, scipy_velocities, method_name= 'Scipy')


plt.figure()

plt.subplot()
plt.plot(euler_positions[:, 0], euler_positions[:,1], 'r--', label = 'Euler Method', linewidth = 2, alpha = 0.7)
plt.plot(RK4_positions[:, 0], RK4_positions[:,1], 'b-.', label = 'RK4 Method', linewidth = 2, alpha = 0.7)
plt.plot(scipy_positions[:, 0], scipy_positions[:,1], color = 'deeppink', label = 'scipy method', linewidth = 2, alpha = 0.7)
plt.plot(analytical_positions[:,0], analytical_positions[:,1], 'g--', label = "Analytical", linewidth = 2, alpha = 0.7)

plt.xlabel('x')
plt.ylabel('y')
plt.title('Two Body Problem')
plt.legend()
plt.show() 

