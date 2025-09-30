import numpy as np 
import matplotlib.pyplot as plt 
from scipy.integrate import solve_ivp 
from scipy.integrate import quad 
from scipy.optimize import newton

from functions import * 
 



pos = [1 , 0]
vel = [0, 1]

G = 1
M = 1
#Here, I solve the Binet Equation in the time domain numerically as there is no closed form solution that connects 
#r(theta) to r(t). I make sure all ellipses are considered. 

#different conic ellipses

def kepler_equation_ellipse(E, M, e):
    """Kepler's equation for ellipse: E - e*sin(E) = M"""
    return E - e*np.sin(E) - M

def kepler_equation_hyperbola(F, M, e):
    """Kepler's equation for hyperbola: e*sinh(F) - F = M"""
    return e*np.sinh(F) - F - M

def parabolic_time_equation(t, G, M, p):
    """
    Parabolic orbit time equation (Barker's equation).
    Returns the true anomaly f given time t.
    """
    # For parabolic orbits: t = sqrt(p^3/GM) * [tan(f/2) + tan^3(f/2)/3]
    # This is solved iteratively for f given t
    def barker_equation(f):
        tan_half_f = np.tan(f/2)
        return np.sqrt(p**3/(G*M)) * (tan_half_f + tan_half_f**3/3) - t
    
    try:
        f = newton(barker_equation, np.sqrt(2*t*np.sqrt(G*M/p**3)))  # Initial guess
        return f
    except:
        return 0  # Fallback
#This function gets the orbital parameters from initial xy conditions and then given their path type, solves the kepler equation numerically for position
#using newton() given through scipy
def get_analytical_position_at_time(t, initial_pos, initial_vel, G, M):
    """
    Get analytical position at specific time t using appropriate Kepler equation.
    """
    # Get orbital parameters using your function
    a_or_p, e, orbit_type = get_orbital_parameters(initial_pos, initial_vel, G, M)
    
    if orbit_type == "ellipse":
        a = a_or_p
        n = np.sqrt(G*M / a**3)  # Mean motion
        M_t = n * t  # Mean anomaly
        
        # Solve Kepler's equation for ellipse
        try:
            E = newton(lambda E: kepler_equation_ellipse(E, M_t, e), M_t)
        except:
            E = M_t  # Fallback
            
        # Position from eccentric anomaly
        x = a * (np.cos(E) - e)
        y = a * np.sqrt(1 - e**2) * np.sin(E)
        
    elif orbit_type == "parabola":
        p = a_or_p
        
        # Solve Barker's equation for parabolic orbit
        f = parabolic_time_equation(t, G, M, p)
        
        # Position from true anomaly
        r = p / (1 + np.cos(f))
        x = r * np.cos(f)
        y = r * np.sin(f)
        
    elif orbit_type == "hyperbola":
        a = a_or_p  # This is actually semi-latus rectum for hyperbola
        # Calculate proper semi-major axis
        energy = 0.5 * np.linalg.norm(initial_vel)**2 - G*M/np.linalg.norm(initial_pos)
        a_real = -G*M / (2*energy)  # True semi-major axis
        
        n = np.sqrt(G*M / np.abs(a_real)**3)  # Mean motion (imaginary for hyperbola)
        M_t = n * t  # Mean anomaly
        
        # Solve Kepler's equation for hyperbola
        try:
            F = newton(lambda F: kepler_equation_hyperbola(F, M_t, e), np.sign(M_t)*np.log(2*abs(M_t)/e + 1))
        except:
            F = np.asinh(M_t/e)  # Fallback
            
        # Position from hyperbolic anomaly
        x = a_real * (e*np.cosh(F) - 1)
        y = a_real * np.sqrt(e**2 - 1) * np.sinh(F)
        
    return np.array([x, y])


def local_truncation_error_analysis(initial_pos, initial_vel, step_sizes, G, M):
    """
    Analyze local truncation error by taking single steps of different sizes
    and comparing with analytical solution.
    
    Local truncation error: error introduced in a single step when starting
    from an exact point.
    
    Parameters:
    -----------
    step_sizes : array-like
        Array of different step sizes to test
    n_steps : int
        Number of steps to take (for single-step LTE, use 1)
    
    Returns:
    --------
    Dictionary with results for both methods
    """
    
    
    # Get analytical solution
    a_or_p, e, orbit_type = get_orbital_parameters(initial_pos, initial_vel, G, M)
    
    # Generate dense analytical solution for comparison
    #analytical_pos = analytical_orbit_conic(a_or_p, e, orbit_type, num_points=10000)
    
    euler_errors = []
    rk4_errors = []
    
    for h in step_sizes:
        print(f"Testing step size h = {h}")
        
        analytical_pos = get_analytical_position_at_time(h, initial_pos, initial_vel, G, M )

        # Single step with Euler method
        pos_euler = list(initial_pos)
        vel_euler = list(initial_vel)
        
        pos_euler, vel_euler = euler_twobody(pos_euler, vel_euler, h, G, M)
        
        # Single step with RK4 method
        pos_rk4 = list(initial_pos)
        vel_rk4 = list(initial_vel)
        
        pos_rk4, vel_rk4 = rk4_twobody(pos_rk4, vel_rk4, h, G, M)
        
        # Find closest analytical points
        euler_error = np.linalg.norm(np.array(pos_euler)-analytical_pos)
        rk4_error = np.linalg.norm(np.array(pos_rk4)-analytical_pos)
        
        euler_errors.append(euler_error)
        rk4_errors.append(rk4_error)
    
    return {
        'step_sizes': np.array(step_sizes),
        'euler_errors': np.array(euler_errors),
        'rk4_errors': np.array(rk4_errors),
        'orbit_type': orbit_type,
        'eccentricity': e
    }

def global_truncation_error_analysis(initial_pos, initial_vel, step_sizes, G, M, t_end=np.pi):
    """
    Analyze global truncation error by running complete simulations
    and comparing final positions with analytical solution.
    
    Global truncation error: accumulated error after many steps.
    
    Parameters:
    -----------
    t_end : float
        Final simulation time
    
    Returns:
    --------
    Dictionary with results for both methods
    
    """ 
    # Get analytical solution
    a_or_p, e, orbit_type = get_orbital_parameters(initial_pos, initial_vel, G, M)
    #analytical_pos = analytical_orbit_conic(a_or_p, e, orbit_type, num_points=10000)
    
    euler_errors = []
    rk4_errors = []
    
    for h in step_sizes:
        n_steps = int(t_end / h)
        print(f"Testing step size h = {h}, n_steps = {n_steps}")
        
        analytical_position = get_analytical_position_at_time(t_end, initial_pos, initial_vel, G, M)

        
        pos_euler = list(initial_pos)
        vel_euler = list(initial_vel)
        
        
        for i in range(n_steps):
            pos_euler, vel_euler = euler_twobody(pos_euler, vel_euler, h, G, M)
        
        # Full simulation with RK4 method
        pos_rk4 = list(initial_pos)
        vel_rk4 = list(initial_vel)
        
        
        for i in range(n_steps):
            
            pos_rk4, vel_rk4 = rk4_twobody(pos_rk4, vel_rk4, h, G, M)
        
        euler_error = np.linalg.norm(np.array(pos_euler)-analytical_position)
        rk4_error = np.linalg.norm(np.array(pos_rk4)-analytical_position)

        euler_errors.append(euler_error)
        rk4_errors.append(rk4_error)    
        
        
    
    return {
        'step_sizes': np.array(step_sizes),
        'euler_errors': np.array(euler_errors),
        'rk4_errors': np.array(rk4_errors),
        'orbit_type': orbit_type,
        'eccentricity': e
    }


plt.figure() 
plt.subplot()
#plotting truncation errors for numerical methods
results = local_truncation_error_analysis(pos, vel, step_sizes= [1, 0.5 , 0.1], G= G, M=M)
plt.loglog(results['step_sizes'], results['euler_errors'], "b--", label = 'Euler', linewidth = 2, alpha = 0.7)
plt.loglog(results['step_sizes'], results['rk4_errors'], "r--", label = 'RK4', linewidth = 2, alpha = 0.7)
plt.xlabel("step_sizes")
plt.ylabel("local truncation")
plt.legend()

plt.figure() 
plt.subplot()
#plotting truncation errors for numerical methods
glob = global_truncation_error_analysis(pos, vel, step_sizes= [1, 0.5 ,0.01], G= G, M=M, t_end = np.pi)

plt.loglog(glob['step_sizes'], glob['euler_errors'], "b--", label = 'Euler', linewidth = 2, alpha = 0.7)
plt.loglog(glob['step_sizes'], glob['rk4_errors'], "r--", label = 'RK4', linewidth = 2, alpha = 0.7)
plt.xlabel("step_sizes")
plt.ylabel("global truncation")
plt.legend()



plt.show()
