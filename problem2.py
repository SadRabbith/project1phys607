import numpy as np 
import matplotlib.pyplot as plt 
from scipy.integrate import solve_ivp 
from scipy.integrate import quad 
from scipy.optimize import newton

from functions import *

from validation import * 

#parameters

M = 1 # you can change the M total here. You already have G in the functions correctly. 
G = 1 #gravitational constant

#problem 2 Density Profile

up = 1000 #Radius 

down= 0

n_steps = [10]

midpoint = [] 
simp = []
trap_q = []
sci =[]

for i in n_steps: 
    mid_result = middle_riemann(function, down, up, i)
    simp_result = Simpson(function, down, up, i)
    trap_result = trap(function, down, up, i)
    

    midpoint.append(mid_result)
    simp.append(simp_result)
    trap_q.append(trap_result)

    print(f"the value for middle riemann's sum = {midpoint}")
    print(f"the value for Simpson's rule = {simp}")
    print(f"the value for the Trapezoidal Rule = {trap_q}")
    
sci_result, sci_error = scipyintegrate(function, down, up)
print(f"the scipy model integral result and its error= {sci_result, sci_error}")

#Truncation Calculation section
def local_truncation_error_integration(f, a, b, method_func, n_values):
    """
    Estimate local truncation error for integration methods.
    
    Local error ≈ error on a single panel when n is large.
    We estimate this by: local_error ≈ global_error / n
    
    This gives us error per panel.
    """
    exact = analytical_integral(a, b)
    h_values = []
    local_errors = []
    
    for n in n_values:
        h = (b - a) / n  # Panel width
        numerical = method_func(f, a, b, n)
        global_error = abs(numerical - exact)
        
        # Estimate local error (error per panel)
        # For most methods, global_error ≈ n * local_error_per_panel
        local_error_estimate = global_error / n
        
        h_values.append(h)
        local_errors.append(local_error_estimate)
    
    return np.array(h_values), np.array(local_errors)

def global_truncation_error_integration(f, a, b, method_func, n_values):
    """
    Calculate global truncation error for integration methods.
    
    Global error = total error over the entire integral.
    """
    exact = analytical_integral(a, b)
    h_values = []
    global_errors = []
    
    for n in n_values:
        h = (b - a) / n  # Panel width
        numerical = method_func(f, a, b, n)
        global_error = abs(numerical - exact)
        
        h_values.append(h)
        global_errors.append(global_error)
    
    return np.array(h_values), np.array(global_errors)

glob_h_rim, glob_e_rim= global_truncation_error_integration(f = function, a=a, b=b, method_func= middle_riemann, n_values = [1, 5, 10, 15, 20, 100, 1000])
loc_h_rim, loc_e_rim = local_truncation_error_integration(f = function, a=a, b=b,method_func=middle_riemann, n_values = [1, 5, 10, 15, 20, 100, 1000])


print("RIEMANN")
print(f"global error = {glob_e_rim}")

print(f"local error = {loc_e_rim}")

glob_h_sim, glob_e_sim= global_truncation_error_integration(f = function, a=a, b=b, method_func= Simpson, n_values = [1, 5, 10, 15, 20, 100, 1000])
loc_h_sim, loc_e_sim = local_truncation_error_integration(f = function, a=a, b=b,method_func= Simpson, n_values = [1, 5, 10, 15, 20, 100, 1000])

print("SIMPSON")
print(f"global error = {glob_e_sim}")

print(f"local error = {loc_e_sim}")


glob_h_trap, glob_e_trap= global_truncation_error_integration(f = function, a=a, b=b, method_func= trap, n_values = [1, 5, 10, 15, 20, 100, 1000])
loc_h_trap, loc_e_trap = local_truncation_error_integration(f = function, a=a, b=b,method_func= trap, n_values = [1, 5, 10, 15, 20, 100, 1000])


print("TRAPEZOIDAL")
print(f"global error = {glob_e_trap}")

print(f"local error = {loc_e_trap}")

loc_e_trap = np.array(loc_e_trap)
loc_e_sim = np.array(loc_e_sim)
loc_e_rim = np.array(loc_e_rim)

glob_e_trap = np.array(glob_e_trap)
glob_e_sim = np.array(glob_e_sim)
glob_e_rim = np.array(glob_e_rim)

n_values =  [1, 5, 10, 15, 20, 100, 1000]

#Plot for local truncation error
plt.figure()
plt.subplot() 
plt.loglog(n_values, loc_e_rim, color = 'deeppink', label = 'Riemann')
plt.loglog(n_values, loc_e_sim, color = 'green', label = 'Simpson')
plt.loglog(n_values, loc_e_trap, color = 'blue', label = 'Trapezoidal')
plt.xlabel('n values')
plt.ylabel('local truncation error')
plt.legend()
plt.show() 

#Plot for global truncation error
plt.figure()
plt.subplot() 
plt.loglog(n_values, glob_e_rim, color = 'deeppink', label = 'Riemann')
plt.loglog(n_values, glob_e_sim, color = 'green', label = 'Simpson')
plt.loglog(n_values, glob_e_trap, color = 'blue', label = 'Trapezoidal')
plt.xlabel('n values')
plt.ylabel('global truncation error')
plt.legend()
plt.show() 

#Validation Test 1, for given tolerance set in functions.py
test_Riemann, passed = limit_integral(function, method_type='Riemann')
print(f"test for Riemann = {test_Riemann}. passed = {passed}")

test_Simp, passed = limit_integral(function, method_type='Simp')
print(f"test for Simpson = {test_Simp}. passed = {passed}")

test_trap, passed = limit_integral(function, method_type= 'Trap')
print(f"test for Trapezoidal = {test_trap}. passed = {passed}")

#Vadiation Test 2: integral for total mass

#Riemann's Sum 

riemann = integral_mass(function, a= 0, b=2, n=10, method_type= 'Riemann', const_dens=5)

#Simpson's Rule 
simp_mass = integral_mass(function, a=0, b=2, n=10, method_type= 'Simpson', const_dens=5)

#Trapezoidal Rule
trap_mass = integral_mass(function, a=0, b=2, n =10, method_type='Trapezoidal', const_dens=5)






