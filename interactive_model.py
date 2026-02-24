"""
Interactive SEIRS-Environment model with real-time parameter adjustment.
Educational interface for exploring model dynamics.
"""
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.integrate import solve_ivp
from model import SEIRSEnvParams, seirs_env_rhs, compute_R0, default_forcing_functions
import warnings
warnings.filterwarnings('ignore')

class SEIRSModelGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SEIRS-Environment Model Interactive Simulator")
        self.root.geometry("1400x900")
        
        # Initialize parameters
        self.params = SEIRSEnvParams()
        
        # Create GUI elements
        self.create_widgets()
        self.update_plot()
    
    def create_widgets(self):
        # Main frame layout
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel for controls
        control_frame = ttk.LabelFrame(main_frame, text="Model Parameters", padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Right panel for plots
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.create_parameter_controls(control_frame)
        self.create_plot_canvas(plot_frame)
    
    def create_parameter_controls(self, parent):
        # Scrollable frame for parameters
        canvas = tk.Canvas(parent, width=300)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.param_vars = {}
        
        # Transmission Parameters
        ttk.Label(scrollable_frame, text="Transmission", font=("Arial", 10, "bold")).pack(pady=(5,0))
        self.add_parameter_slider(scrollable_frame, "beta_D", "Direct transmission β_D", 0.01, 1.0, 0.01)
        self.add_parameter_slider(scrollable_frame, "beta_W", "Water transmission β_W", 0.01, 1.0, 0.01)
        self.add_parameter_slider(scrollable_frame, "beta_H", "Highway transmission β_H", 0.01, 1.0, 0.01)
        
        # Disease Progression
        ttk.Label(scrollable_frame, text="Disease Progression", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.add_parameter_slider(scrollable_frame, "sigma", "Progression rate σ", 0.05, 1.0, 0.05)
        self.add_parameter_slider(scrollable_frame, "gamma", "Recovery rate γ", 0.02, 0.5, 0.02)
        self.add_parameter_slider(scrollable_frame, "omega", "Immunity loss ω", 0.0, 0.1, 0.005)
        
        # Environmental Parameters
        ttk.Label(scrollable_frame, text="Environmental", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.add_parameter_slider(scrollable_frame, "rho_W", "Water shedding ρ_W", 0.1, 5.0, 0.1)
        self.add_parameter_slider(scrollable_frame, "rho_H", "Highway shedding ρ_H", 0.1, 5.0, 0.1)
        self.add_parameter_slider(scrollable_frame, "delta_W", "Water decay δ_W", 0.1, 5.0, 0.1)
        self.add_parameter_slider(scrollable_frame, "delta_H", "Highway decay δ_H", 0.2, 10.0, 0.2)
        self.add_parameter_slider(scrollable_frame, "kappa", "Road→water transfer κ", 0.0, 1.0, 0.05)
        
        # Pathway Switches
        ttk.Label(scrollable_frame, text="Pathway Switches", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.add_checkbox(scrollable_frame, "chi_D", "Direct transmission")
        self.add_checkbox(scrollable_frame, "chi_W", "Water pathway") 
        self.add_checkbox(scrollable_frame, "chi_H", "Highway pathway")
        
        # Model Structure
        ttk.Label(scrollable_frame, text="Model Structure", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.add_checkbox(scrollable_frame, "q", "Include latency (E compartment)")
        self.add_checkbox(scrollable_frame, "p", "Include immunity (R compartment)")
        
        # Control buttons
        button_frame = ttk.Frame(scrollable_frame)
        button_frame.pack(pady=20, fill=tk.X)
        
        ttk.Button(button_frame, text="Update Plot", command=self.update_plot).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="Reset", command=self.reset_parameters).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="Export", command=self.export_data).pack(side=tk.LEFT, padx=2)
        
        # R0 display
        self.r0_var = tk.StringVar()
        ttk.Label(scrollable_frame, text="Basic Reproduction Number:", font=("Arial", 9, "bold")).pack(pady=(15,0))
        ttk.Label(scrollable_frame, textvariable=self.r0_var, font=("Arial", 12, "bold"), 
                 foreground="red").pack()
    
    def add_parameter_slider(self, parent, param_name, label, min_val, max_val, resolution):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(frame, text=label, width=20, anchor='w').pack(side=tk.LEFT)
        
        var = tk.DoubleVar()
        var.set(getattr(self.params, param_name))
        self.param_vars[param_name] = var
        
        scale = ttk.Scale(frame, from_=min_val, to=max_val, variable=var, 
                         orient=tk.HORIZONTAL, length=120)
        scale.pack(side=tk.LEFT, padx=5)
        
        value_label = ttk.Label(frame, text=f"{var.get():.3f}", width=8)
        value_label.pack(side=tk.RIGHT)
        
        def update_label(*args):
            value_label.config(text=f"{var.get():.3f}")
            self.update_parameters()
        
        var.trace('w', update_label)
    
    def add_checkbox(self, parent, param_name, label):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        
        var = tk.IntVar()
        var.set(getattr(self.params, param_name))
        self.param_vars[param_name] = var
        
        checkbox = ttk.Checkbutton(frame, text=label, variable=var)
        checkbox.pack(side=tk.LEFT)
        
        var.trace('w', lambda *args: self.update_parameters())
    
    def update_parameters(self):
        """Update parameter object from GUI values."""
        for param_name, var in self.param_vars.items():
            setattr(self.params, param_name, var.get())
        
        # Update R0 display
        try:
            r0 = compute_R0(self.params)
            color = "red" if r0 > 1 else "green"
            self.r0_var.set(f"R₀ = {r0:.3f}")
            # Update R0 label color based on threshold
        except:
            self.r0_var.set("R₀ = Error")
    
    def create_plot_canvas(self, parent):
        """Create matplotlib canvas for plotting."""
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Create subplots
        self.ax1 = self.fig.add_subplot(221)  # Host dynamics
        self.ax2 = self.fig.add_subplot(222)  # Environmental reservoirs
        self.ax3 = self.fig.add_subplot(223)  # Total population
        self.ax4 = self.fig.add_subplot(224)  # Phase plot
        
        self.fig.tight_layout()
    
    def update_plot(self):
        """Update all plots with current parameters."""
        try:
            self.update_parameters()
            
            # Run simulation
            y0 = np.array([990, 0, 10, 0, 0.1, 0.1])  # Initial conditions
            sol = solve_ivp(seirs_env_rhs, (0, 365), y0, 
                          args=(self.params, default_forcing_functions()),
                          method='Radau', dense_output=True,
                          rtol=1e-6, atol=1e-8)
            
            if not sol.success:
                messagebox.showerror("Error", f"Simulation failed: {sol.message}")
                return
            
            # Generate dense time points for smooth plotting
            t = np.linspace(0, 365, 1000)
            y = sol.sol(t)
            
            # Clear previous plots
            for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
                ax.clear()
            
            # Plot 1: Host dynamics
            self.ax1.plot(t, y[0], label='Susceptible (S)', color='blue', linewidth=2)
            if self.params.q == 1:  # Only plot E if latency enabled
                self.ax1.plot(t, y[1], label='Exposed (E)', color='orange', linewidth=2)
            self.ax1.plot(t, y[2], label='Infectious (I)', color='red', linewidth=2)
            if self.params.p == 1:  # Only plot R if immunity enabled
                self.ax1.plot(t, y[3], label='Recovered (R)', color='green', linewidth=2)
            
            self.ax1.set_xlabel('Time (days)')
            self.ax1.set_ylabel('Host density')
            self.ax1.set_title('Host Population Dynamics')
            self.ax1.legend()
            self.ax1.grid(True, alpha=0.3)
            
            # Plot 2: Environmental reservoirs
            if self.params.chi_W == 1:
                self.ax2.plot(t, y[4], label='Water (W)', color='cyan', linewidth=2)
            if self.params.chi_H == 1:
                self.ax2.plot(t, y[5], label='Highway (H)', color='brown', linewidth=2)
            
            self.ax2.set_xlabel('Time (days)')
            self.ax2.set_ylabel('Pathogen concentration')
            self.ax2.set_title('Environmental Reservoirs')
            self.ax2.legend()
            self.ax2.grid(True, alpha=0.3)
            
            # Plot 3: Total population
            N_total = y[0] + y[1] + y[2] + y[3]
            self.ax3.plot(t, N_total, label='Total (N)', color='black', linewidth=2)
            self.ax3.set_xlabel('Time (days)')
            self.ax3.set_ylabel('Total hosts')
            self.ax3.set_title('Total Population')
            self.ax3.legend()
            self.ax3.grid(True, alpha=0.3)
            
            # Plot 4: I-W phase plot (if water pathway enabled)
            if self.params.chi_W == 1:
                self.ax4.plot(y[2], y[4], color='purple', alpha=0.7, linewidth=1)
                self.ax4.set_xlabel('Infectious hosts (I)')
                self.ax4.set_ylabel('Water pathogen (W)')
                self.ax4.set_title('I-W Phase Plot')
            else:
                self.ax4.text(0.5, 0.5, 'Water pathway\ndisabled', 
                            transform=self.ax4.transAxes, ha='center', va='center')
                self.ax4.set_title('I-W Phase Plot')
            
            self.ax4.grid(True, alpha=0.3)
            
            # Refresh canvas
            self.canvas.draw()
            
        except Exception as e:
            messagebox.showerror("Error", f"Plot update failed: {str(e)}")
    
    def reset_parameters(self):
        """Reset all parameters to defaults."""
        self.params = SEIRSEnvParams()
        
        # Update GUI elements
        for param_name, var in self.param_vars.items():
            var.set(getattr(self.params, param_name))
        
        self.update_plot()
    
    def export_data(self):
        """Export current simulation data to CSV."""
        try:
            from tkinter import filedialog
            import pandas as pd
            
            # Run simulation
            y0 = np.array([990, 0, 10, 0, 0.1, 0.1])
            sol = solve_ivp(seirs_env_rhs, (0, 365), y0, 
                          args=(self.params, default_forcing_functions()),
                          method='Radau', dense_output=True)
            
            t = np.linspace(0, 365, 1000)
            y = sol.sol(t)
            
            # Create DataFrame
            data = {
                'time': t,
                'S': y[0],
                'E': y[1], 
                'I': y[2],
                'R': y[3],
                'W': y[4],
                'H': y[5]
            }
            df = pd.DataFrame(data)
            
            # Save file
            filename = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            
            if filename:
                df.to_csv(filename, index=False)
                messagebox.showinfo("Success", f"Data exported to {filename}")
                
        except ImportError:
            messagebox.showerror("Error", "pandas not available for export")
        except Exception as e:
            messagebox.showerror("Error", f"Export failed: {str(e)}")

def main():
    root = tk.Tk()
    app = SEIRSModelGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()