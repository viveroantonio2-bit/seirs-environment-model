"""
Simulation driver for SEIRS-Environment model.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from model import SEIRSEnvParams, seirs_env_rhs, compute_R0, default_forcing_functions
import warnings
warnings.filterwarnings('ignore')

def run_simulation(params: SEIRSEnvParams, 
                   t_span: Tuple[float, float] = (0, 365),
                   y0: Optional[np.ndarray] = None,
                   forcing: dict = None,
                   method: str = 'Radau') -> object:
    """Run SEIRS-Environment simulation.
    
    Args:
        params: model parameters
        t_span: time span (days)
        y0: initial conditions [S0, E0, I0, R0, W0, H0]
        forcing: forcing functions dict
        method: ODE solver method (Radau recommended for stiff systems)
        
    Returns:
        scipy solution object
    """
    params.validate()
    
    if y0 is None:
        # Default initial conditions
        N0 = params.Lambda / params.mu if params.mu > 0 else 1000
        y0 = np.array([N0 - 1, 0, 1, 0, 0.1, 0.1])  # 1 initial infectious
    
    if forcing is None:
        forcing = default_forcing_functions()
    
    # Solve ODE system
    sol = solve_ivp(seirs_env_rhs, t_span, y0, 
                    args=(params, forcing),
                    method=method, dense_output=True,
                    rtol=1e-8, atol=1e-10)
    
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    
    return sol

def plot_simulation(sol, params: SEIRSEnvParams, save_path: str = None):
    """Plot simulation results."""
    t = np.linspace(sol.t[0], sol.t[-1], 1000)
    y = sol.sol(t)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Host dynamics
    ax1.plot(t, y[0], label='Susceptible (S)', color='blue')
    ax1.plot(t, y[1], label='Exposed (E)', color='orange')  
    ax1.plot(t, y[2], label='Infectious (I)', color='red')
    ax1.plot(t, y[3], label='Recovered (R)', color='green')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Host density (hosts/ha)')
    ax1.set_title('Host Population Dynamics')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Environmental reservoirs
    ax2.plot(t, y[4], label='Water (W)', color='cyan')
    ax2.plot(t, y[5], label='Highway (H)', color='brown')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Pathogen concentration')
    ax2.set_title('Environmental Reservoirs')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Total population
    N_total = y[0] + y[1] + y[2] + y[3]
    ax3.plot(t, N_total, label='Total (N)', color='black')
    ax3.set_xlabel('Time (days)')
    ax3.set_ylabel('Total hosts')
    ax3.set_title('Population Conservation')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Phase plot: I vs W
    ax4.plot(y[2], y[4], color='purple', alpha=0.7)
    ax4.set_xlabel('Infectious hosts (I)')
    ax4.set_ylabel('Water pathogen (W)')
    ax4.set_title('I-W Phase Plot')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()

def main():
    """Demo simulation with baseline parameters."""
    print("SEIRS-Environment Model Demo")
    print("=" * 40)
    
    # Baseline parameters
    params = SEIRSEnvParams()
    print(f"R0 = {compute_R0(params):.3f}")
    
    # Run simulation
    print("Running simulation...")
    sol = run_simulation(params, t_span=(0, 365))
    
    # Plot results
    plot_simulation(sol, params)
    
    # Test model reductions
    print("\nTesting model reductions:")
    
    # SIR model (q=0, p=1, omega=0)
    params_sir = SEIRSEnvParams(q=0, p=1, omega=0.0)
    sol_sir = run_simulation(params_sir, t_span=(0, 365))
    print(f"SIR R0 = {compute_R0(params_sir):.3f}")
    
    # Environment-only (chi_D=0) 
    params_env = SEIRSEnvParams(chi_D=0)
    sol_env = run_simulation(params_env, t_span=(0, 365))
    print(f"Environment-only R0 = {compute_R0(params_env):.3f}")

if __name__ == "__main__":
    main()