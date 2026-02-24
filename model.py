"""
SEIRS-Environment model for plant-pathogen dynamics with dual transport pathways.
"""
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import warnings

@dataclass
class SEIRSEnvParams:
    """Parameters for SEIRS-Environment model.
    
    All rates in units of day^-1 unless specified.
    Host densities in hosts/ha.
    """
    # Host demographic parameters
    Lambda: float = 1.0      # recruitment rate [hosts/ha/day]
    mu: float = 1e-3         # natural mortality rate [1/day]
    
    # Transmission parameters
    beta_D: float = 0.1      # direct transmission coefficient [1/day]
    beta_W: float = 0.2      # water exposure coefficient [1/day] 
    beta_H: float = 0.15     # highway exposure coefficient [1/day]
    
    # Disease progression parameters
    sigma: float = 0.2       # latency progression rate [1/day]
    gamma: float = 0.1       # recovery rate [1/day]
    omega: float = 0.01      # immunity loss rate [1/day]
    alpha: float = 0.05      # disease mortality rate [1/day]
    
    # Environmental parameters
    rho_W: float = 1.0       # water shedding rate [1/day]
    rho_H: float = 0.5       # highway shedding rate [1/day]
    delta_W: float = 1.0     # water decay rate [1/day]
    delta_H: float = 2.0     # highway decay rate [1/day]
    kappa: float = 0.1       # highway→water transfer rate [1/day]
    
    # Saturation parameters (optional)
    K_W: float = 1.0         # water half-saturation [dimensionless]
    K_H: float = 1.0         # highway half-saturation [dimensionless]
    
    # Structural switches
    q: int = 1               # latency switch: 0=skip E, 1=include E
    p: int = 1               # immunity switch: 0=no immunity, 1=immunity
    chi_D: int = 1           # direct transmission switch
    chi_W: int = 1           # water pathway switch
    chi_H: int = 1           # highway pathway switch
    
    # Model options
    saturating: bool = False # use saturating dose-response
    
    def validate(self) -> None:
        """Validate parameter consistency."""
        assert self.q in {0, 1}, "q must be 0 or 1"
        assert self.p in {0, 1}, "p must be 0 or 1"
        assert all(x in {0, 1} for x in [self.chi_D, self.chi_W, self.chi_H]), \
            "pathway switches must be 0 or 1"
        assert all(x >= 0 for x in [self.Lambda, self.mu, self.beta_D, self.beta_W, 
                                   self.beta_H, self.sigma, self.gamma, self.alpha,
                                   self.rho_W, self.rho_H, self.delta_W, self.delta_H]), \
            "rates must be non-negative"

def default_forcing_functions():
    """Default constant forcing functions."""
    return {
        'F_W': lambda t: 1.0,    # water contact multiplier
        'F_H': lambda t: 1.0,    # highway exposure multiplier  
        'phi_W': lambda t: 0.1,  # water export rate
        'phi_H': lambda t: 0.1,  # highway removal rate
        'P': lambda t: 0.1       # precipitation intensity
    }

def seirs_env_rhs(t: float, y: np.ndarray, params: SEIRSEnvParams, 
                  forcing: dict = None) -> np.ndarray:
    """Right-hand side of SEIRS-Environment ODE system.
    
    Args:
        t: time
        y: state vector [S, E, I, R, W, H]
        params: model parameters
        forcing: dict of forcing functions
        
    Returns:
        dy/dt: derivative vector
    """
    if forcing is None:
        forcing = default_forcing_functions()
    
    S, E, I, R, W, H = y
    N = max(S + E + I + R, 1e-12)  # prevent division by zero
    
    # Forcing functions
    F_W = forcing['F_W'](t)
    F_H = forcing['F_H'](t)
    phi_W = forcing['phi_W'](t)
    phi_H = forcing['phi_H'](t)
    P = forcing['P'](t)
    
    # Dose-response functions
    if params.saturating:
        g_W = W / (params.K_W + W)
        g_H = H / (params.K_H + H)
    else:
        g_W = W
        g_H = H
    
    # Force of infection
    lambda_foi = (params.chi_D * params.beta_D * (I / N) +
                  params.chi_W * params.beta_W * F_W * g_W +
                  params.chi_H * params.beta_H * F_H * g_H)
    
    # Host dynamics
    dS = params.Lambda - params.mu * S - lambda_foi * S + params.omega * R
    dE = params.q * lambda_foi * S - (params.sigma + params.mu) * E
    dI = (1 - params.q) * lambda_foi * S + params.sigma * E - (params.gamma + params.mu + params.alpha) * I
    dR = params.p * params.gamma * I - (params.omega + params.mu) * R
    
    # Environmental dynamics
    dW = (params.chi_W * params.rho_W * (I / N) + 
          params.chi_H * params.chi_W * params.kappa * P * H - 
          (params.delta_W + phi_W) * W)
    
    dH = (params.chi_H * params.rho_H * (I / N) - 
          (params.delta_H + phi_H + params.chi_W * params.kappa * P) * H)
    
    return np.array([dS, dE, dI, dR, dW, dH])

def compute_R0(params: SEIRSEnvParams) -> float:
    """Compute basic reproduction number R0.
    
    Uses next-generation matrix approach for SEIRS model with 
    environmental reservoirs (linear dose-response assumed).
    """
    # Probability of surviving latent period
    prob_infectious = params.sigma / (params.sigma + params.mu)
    
    # Mean infectious period
    mean_infectious = 1.0 / (params.gamma + params.mu + params.alpha)
    
    # Direct transmission component
    R0_direct = params.chi_D * params.beta_D * mean_infectious
    
    # Water-mediated component
    water_decay = params.delta_W + 0.1  # assume baseline export
    R0_water = (params.chi_W * params.beta_W * params.rho_W * mean_infectious) / water_decay
    
    # Highway-mediated component  
    highway_decay = params.delta_H + 0.1  # assume baseline export
    R0_highway = (params.chi_H * params.beta_H * params.rho_H * mean_infectious) / highway_decay
    
    return prob_infectious * (R0_direct + R0_water + R0_highway)