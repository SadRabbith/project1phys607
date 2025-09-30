import numpy as np 
import matplotlib.pyplot as plt 
from scipy.integrate import quad 

from functions import *
G = 1 
M = 1


def validate_energy_conservation(positions, velocities, method_name):
    """
    Check if energy is conserved throughout the orbit.

    finds the energy from the first position and velocities

    checks if energy changes with a change in time step
    
    Returns:
    - energies: array of energies at each time step
    - max_error: maximum relative energy error
    - mean_error: mean relative energy error
    """
    energies = []
    
    for pos, vel in zip(positions, velocities):
        r = np.sqrt(pos[0]**2 + pos[1]**2)
        v_mag = np.sqrt(vel[0]**2 + vel[1]**2)
        energy = 0.5 * v_mag**2 - G*M/r
        energies.append(energy)
    
    energies = np.array(energies)
    initial_energy = energies[0]
    
    # Calculate relative errors
    relative_errors = np.abs(energies - initial_energy) / abs(initial_energy)
    max_error = np.max(relative_errors)
    mean_error = np.mean(relative_errors)
    
    print(f"\n=== ENERGY CONSERVATION - {method_name.upper()} ===")
    print(f"Initial energy: {initial_energy:.8f}")
    print(f"Final energy:   {energies[-1]:.8f}")
    print(f"Energy drift:   {energies[-1] - initial_energy:.8f}")
    print(f"Max rel. error: {max_error:.2e}")
    print(f"Mean rel. error: {mean_error:.2e}")
    
    return energies, max_error, mean_error

def validate_angular_momentum_conservation(positions, velocities, method_name):
    """
    Check if angular momentum is conserved throughout the orbit.
    """
    angular_momenta = []
    
    for pos, vel in zip(positions, velocities):
        L = pos[0]*vel[1] - pos[1]*vel[0]  # z-component of angular momentum
        angular_momenta.append(L)
    
    angular_momenta = np.array(angular_momenta)
    initial_L = angular_momenta[0]
    
    relative_errors = np.abs(angular_momenta - initial_L) / abs(initial_L)
    max_error = np.max(relative_errors)
    mean_error = np.mean(relative_errors)
    
    print(f"\n=== ANGULAR MOMENTUM CONSERVATION - {method_name.upper()} ===")
    print(f"Initial L: {initial_L:.8f}")
    print(f"Final L:   {angular_momenta[-1]:.8f}")
    print(f"L drift:   {angular_momenta[-1] - initial_L:.8f}")
    print(f"Max rel. error: {max_error:.2e}")
    print(f"Mean rel. error: {mean_error:.2e}")
    
  
    return angular_momenta, max_error, mean_error




#problem 2

def integral_mass(f, a, b, n, method_type, const_dens): 
    """
    Parameters
    
    f = function of r 
    a = lower mass
    b = upper mass
    method_type = integral method type, takes in strings - 'Simpson' 'Riemann' 'Trapezoidal'
    const_dens = takes in a number value, int

    Returns the integral mass and its absolute, relative errors

"""
    exact_mass = 4 * np.pi * analytical_integral(a, b) * const_dens

    integral_result = 0.0

    if method_type == 'Simpson': 
        integral_result = Simpson(f, a, b, n)
        
        
    elif method_type == 'Riemann': 
        integral_result = middle_riemann(f, a, b, n) 
    
    elif method_type == 'Trapezoidal':
        integral_result = trap(f, a, b, n)
    
     

    mass = 4 * np.pi * const_dens * integral_result

    print(f"the mass result for {method_type} = {mass}")

    err = mass - exact_mass

    rel_err = err / exact_mass

    if rel_err < 1e-6: 
        print(f"PASS, total mass for {method_type} matches analytical")
    else: 
        print(f"FAIL, total mass for {method_type} not conserved. ")

    print(f"Absolute Error: {err}")
    print(f"Relative Error: {rel_err}")

def limit_integral(f, method_type, a=0, b=0, n=10, tol_limit= 1e-6):
    """ 
    Parameters: 
    f = function 
    method_type = str, for "Simpson" "Riemann" "Trapezoidal" 
    tol_limit = tolerance, can be overrriden at implementation 

    Return: 
    Checks if the integral goes to zero, tolerance set 
    """
    if method_type == "Simpson":
        test = Simpson(f, a, b , n)

    elif method_type == "Riemann":
        test = middle_riemann(f, a, b , n)

    elif method_type == "Trapezoidal": 
        test = trap(f, a, b , n)

    

    # Check closeness to zero
    passed = np.isclose(test, 0.0, atol=tol_limit)

    return test, passed 
