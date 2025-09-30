import numpy as np 
import matplotlib.pyplot as plt 
from scipy.integrate import solve_ivp 
from scipy.integrate import quad 
from scipy.optimize import newton 

#functions for problem 1

def get_orbital_parameters(initial_pos, initial_vel, G, M):
    """
    Calculate orbital parameters from initial conditions.
    """
    r0 = np.linalg.norm(initial_pos)
    v0 = np.linalg.norm(initial_vel)
    
    # Specific energy
    energy = 0.5 * v0**2 - G*M/r0
    
    # Angular momentum (magnitude)
    L = np.abs(np.cross(initial_pos, initial_vel))
    
    # Semi-latus rectum
    p = L**2 / (G*M)
    
    if energy < -1e-10:  # Ellipse (with small tolerance)
        a = -G*M / (2*energy)
        e = np.sqrt(1 - p/a)
        return a, e, "ellipse"
    elif abs(energy) <= 1e-10:  # Parabola (nearly zero energy)
        e = 1.0
        return p, e, "parabola"
    else:  # Hyperbola
        a = G*M / (2*energy)  # Note: positive for hyperbola
        e = np.sqrt(1 + p/a)
        return p, e, "hyperbola"

def acceleration(r, G, M): 
    """
    Returns acceleration in the xy plane
    """
    x,y = r
    r_mag = np.sqrt(x**2 + y**2)
    ax = - (G*M / r_mag**3)*x 
    ay = - (G*M / r_mag**3)*y 
    return np.array([ax,ay])
 
def euler_twobody(position, velocity, time_step, G, M):
    """
    Parameters: initial position, velocity, time_step, G, and M
    
    Returns: next position and velocity in the xy plane
    
    """

    x,y = position

    vx, vy = velocity

    r = (x**2 +y**2)**0.5

    ax = - (G*M) * (1/(r**3)) * x
    ay = - (G*M) * (1/(r**3)) * y

    new_x = x + vx * time_step

    new_vx = vx + ax*time_step

    new_y = y + vy * time_step

    new_vy = vy + ay * time_step 


    return [new_x, new_y] , [new_vx , new_vy]

def rk4_twobody(position, velocity, time_step, G, M): 
    """
    Parameters: initial position, velocity, time_step, G, and M
    
    Returns: next position and velocity in the xy plane
    """

    r = np.array(position)
    v = np.array(velocity)

    h = time_step

    #k1 values

    k1_r = v 
    k1_v = acceleration(r, G, M)

    #k2 values

    k2_r = v + 0.5*h*k1_v 
    k2_v = acceleration(r + 0.5*h*k1_r, G, M)

    #k3 values 

    k3_r = v + 0.5*h*k2_v
    k3_v = acceleration(r + 0.5*h*k2_r, G, M)

    #k4 values

    k4_r = v + h * k3_v 
    k4_v = acceleration(r + h*k3_r, G, M)

    new_r = r + (h/6)*(k1_r + 2*k2_r +2*k3_r +k4_r)
    new_v = v + (h/6)*(k1_v + 2*k2_v +2*k3_v +k4_v)

    return new_r , new_v 

def scipymodel(position, velocity, time_step, G, M):
    """
    Parameters: initial position, velocity, time_step, G, and M
    
    Returns: next position and velocity in the xy plane by using scipy numerical model
    """
    x,y = position 
    vx, vy = velocity 

    state = [x, y, vx, vy]  

    r = (x**2 + y**2)**0.5
    
    def two_body(t, state, G, M):
        
        x, y, vx, vy = state
        
        ax = -(G*M / r**3)*x
        ay = -(G*M / r**3)*y

        return [vx, vy, ax, ay]


    t_span = (0, time_step)

    t_eval = np.linspace(0, time_step, 1000)

    sol = solve_ivp(two_body, t_span, state, t_eval = t_eval,args = (G,M)) #two_body needs to be a function describing the system

    x_new, y_new = sol.y[0][-1], sol.y[1][-1]
    vx_new, vy_new = sol.y[2][-1], sol.y[3][-1]

    return [x_new ,y_new], [vx_new, vy_new]

# Analytical (Ellipse from Kepler)



def analytical_orbit_conic(a_or_p, e, orbit_type="ellipse", num_points=500):
    """
    Analytic two-body orbit solution for any conic (ellipse, parabola, hyperbola).
    
    Parameters
    
    a_or_p : 
        - If orbit_type == "ellipse": semi-major axis a
        - If orbit_type == "parabola" or "hyperbola": semi-latus rectum p
    e : 
        Eccentricity (0 ≤ e < 1: ellipse, e = 1: parabola, e > 1: hyperbola)
    orbit_type : 
        "ellipse", "parabola", or "hyperbola"
    num_points : 
        Number of points to compute
    
    Returns
    
    positions : 
        Array of shape (num_points, 2) with [x, y] coordinates
    """
    
    if orbit_type == "ellipse":
        a = a_or_p
        p = a * (1 - e**2)
        theta = np.linspace(0, 2*np.pi, num_points)
    elif orbit_type == "parabola":
        p = a_or_p
        # parabola has infinite extent → restrict theta near periapsis
        theta = np.linspace(-np.pi/2, np.pi/2, num_points)
    elif orbit_type == "hyperbola":
        p = a_or_p
        # hyperbola → restrict to physically meaningful branch
        theta_max = np.arccos(-1/e)  # asymptote angle
        theta = np.linspace(-theta_max, theta_max, num_points)
    else:
        raise ValueError("orbit_type must be 'ellipse', 'parabola', or 'hyperbola'")
    
    r = p / (1 + e*np.cos(theta))
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return np.vstack((x, y)).T



#problem 2 Density Profile

#Midpoint Riemann's Sum 

row = 1 
b = 2
a = 1
#integrand

def function(r):
    f = r**2 
    return f


def middle_riemann(f, a, b, n):

    """
    Parameters: 
    
    a = lower bound 
    
    b = upper bound 
    
    Returns the numerical solution from middle riemann
    
    """ 
    delta = (b-a) / n

    integral = 0 

    for i in range(n): 
        midpoint = a + (i * delta) + (delta / 2)

        integral = integral + f(midpoint) *delta
    
    return row * integral 

def Simpson(f, a, b, n): 
    """
    Parameters: 
    
    a = lower bound 
    
    b = upper bound 
    
    Returns the Simpson's rule solution
    """
    if n % 2 != 0:
        n += 1
    
    h = (b - a) / n 
    integral = f(a) + f(b) 
    
    for i in range(1, n, 2): 
        integral += 4 * f(a + i*h)
    
    for i in range(2, n-1, 2):
        integral += 2 * f(a + i*h)
    
    return (h/3) * integral


def trap(f, a, b, n): 
    """
    Parameters: 
    
    a = lower bound 
    
    b = upper bound 
    
    Returns the trapezoidal solution

    """
    h = (b - a) / n 
    integral = (f(a) + f(b)) / 2 

    for i in range(1,n): 
        integral = integral + f(a + i * h)
 
    return integral * h * row 

def scipyintegrate(f, a = 0, b = 1):
    """
    Parameters: 
    
    a = lower bound 
    
    b = upper bound 
    
    Returns the numerical solution from scipy
    """
    f = function 
    result, error = quad(function, a, b)
    return result*row, error

def analytical_integral(a,b): 
    """
    Parameters: 
    
    a = lower bound 
    
    b = upper bound 
    
    Returns the analyical solution"""

    return row * ((b**3 - a**3) / 3 )

exact = analytical_integral(a,b)

def error(f, a, b, n, method_type): 
    """
    Return absolute and relative error compared to the analytical solution
    
    """
    exact = analytical_integral(a,b)

    if method_type == 'Riemann': 
        riemann_val = middle_riemann(f, a, b, n)
        abs_error = np.abs(riemann_val - exact)
        rel_error = abs_error / exact

    if method_type == 'Trapezoidal': 
        trap_val = trap(f, a, b, n)
        
        abs_error = np.abs(trap_val - exact)
        rel_error = abs_error / exact

    if method_type == 'Simpson':
        simp_val = Simpson(f, a, b, n)        
        abs_error = np.abs(simp_val - exact)
        rel_error = abs_error / exact


