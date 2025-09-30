# Numerical Methods for Two-Body Orbits and Density Profile Integration

This repository has numerical solutions to the **Two-Body Problem** (Keplerian Orbits) via the Forward Euler, RK4, and scipy model. It also numerically solves **Density Profile** for constant density to calculate total mass. Validation and truncation error analysis is included for every process. 
## Project Overview

The project is split into two main numerical problems:

1.  **Two-Body Problem (problem1.py, truncation_problem1.py):** Simulates the motion of a smaller mass orbiting a central mass under a gravitational force. It implements the **Euler** and **Runge-Kutta 4 (RK4)** methods, and uses a built-in `scipy` solver for comparison. It also includes an analysis of local and global truncation errors.
2.  **Density Profile Integration (problem2.py):** Calculates the total mass of a spherically symmetric object. It compares the **Midpoint Riemann**, **Simpson's Rule**, and **Trapezoidal Rule** numerical integration rules. It also analyzes the local and global truncation errors for these methods.

## Setup and Requirements

The scripts are written in Python and require the following libraries:

* **numpy** (for numerical operations)
* **matplotlib** (for plotting results)
* **scipy** (for numerical integration (`quad`), ODE solving (`solve_ivp`), and root finding (`newton`))


## What is contained in each file: 

functions.py	All the functions used for mathematical calculations, including: two-body acceleration, Euler, RK4, and SciPy-based time-steppers, analytical conic section orbit calculator, and numerical integration rules (Riemann, Simpson, Trapezoidal).

validation.py	Functions for validating the numerical methods, specifically checking the conservation of Energy and Angular Momentum for the two-body problem, and validating mass calculation for the density profile.

problem1.py	Main script for the Two-Body Problem. It runs the orbit simulation using Euler, RK4, and SciPy methods, prints conservation validation results, and plots the resulting orbits against the analytical solution.

truncation_problem1.py	Script dedicated to analyzing the Local and Global Truncation Error for the Euler and RK4 methods in the two-body problem. It generates log-log plots of error vs. step size. This was made strictly due to the sheer size of problem 1 and for ease of parsing through. 

problem2.py	Main script for the Density Profile Integration. It computes the integral using various methods, validates the total mass calculation, calculates and prints truncation errors, and generates log-log plots of error vs. N (number of steps).