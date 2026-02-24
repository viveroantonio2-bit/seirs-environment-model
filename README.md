# SEIRS-Environment Model

A generalized plant host-pathogen compartmental model with dual environmental transport pathways (water and roadway) for epidemiological research and education.

## Features

- **Complete SEIRS dynamics** with structural flexibility
- **Dual environmental pathways** (water + highway/roadway transport)
- **Interactive GUI** for parameter exploration
- **Model reduction capabilities** (SIR, SEIR, SIS variants)
- **Publication-ready visualizations**

## Quick Start
```bash
# Clone the repository
git clone https://github.com/viveroantonio2-bit/seirs-environment-model.git
cd seirs-environment-model

# Set up Python environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
python tests/tests.py

# Basic simulation
python src/simulate.py

# Interactive GUI
python src/interactive_model.py
```

## Project Structure
```
seirs-environment-model/
├── src/
│   ├── model.py              # Core SEIRS-Environment model
│   ├── simulate.py           # Basic simulation runner
│   └── interactive_model.py  # Interactive GUI version
├── tests/
│   └── tests.py             # Unit tests and validation
├── docs/                    # Documentation
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── run_model.py            # Simple launcher script
└── .gitignore              # Git ignore rules
```

## Model Overview

The model tracks:
- **Host compartments**: S(usceptible) → E(xposed) → I(nfectious) → R(ecovered)
- **Environmental reservoirs**: Water (W) and Highway/roadway (H) pathogen concentrations
- **Transport mechanisms**: Direct transmission, water-mediated, and highway-mediated spread

### Key Equations
```
dS/dt = Λ - μS - λ(t)S + ωR
dE/dt = q·λ(t)S - (σ + μ)E  
dI/dt = (1-q)·λ(t)S + σE - (γ + μ + α)I
dR/dt = p·γI - (ω + μ)R

dW/dt = χ_W·ρ_W·(I/N) + κ·P(t)·H - (δ_W + φ_W(t))W
dH/dt = χ_H·ρ_H·(I/N) - (δ_H + φ_H(t) + κ·P(t))H

λ(t) = χ_D·β_D·(I/N) + χ_W·β_W·W + χ_H·β_H·H
```

## Model Reductions

| Target Model | Parameter Settings |
|--------------|-------------------|
| SIR          | q=0, p=1, ω=0 |
| SEIR         | q=1, p=1, ω=0 |
| SIS          | q=0, p=0 |
| Direct-only  | χ_W=0, χ_H=0 |
| Water-only   | χ_D=0, χ_H=0 |

## Usage Examples

### Basic Simulation
```python
from src.model import SEIRSEnvParams
from src.simulate import run_simulation, plot_simulation

# Default parameters
params = SEIRSEnvParams()
sol = run_simulation(params, t_span=(0, 365))
plot_simulation(sol, params)
```

### Interactive GUI
```bash
python src/interactive_model.py
```

### Custom Configuration
```python
# Water-only transmission
params = SEIRSEnvParams(
    chi_D=0,      # Disable direct transmission
    chi_H=0,      # Disable highway pathway
    beta_W=0.3    # Strong water transmission
)

sol = run_simulation(params)
plot_simulation(sol, params)
```

## One-liner Installation
```bash
git clone https://github.com/viveroantonio2-bit/seirs-environment-model.git && cd seirs-environment-model && python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt && python run_model.py
```

## License

MIT License - Open source for research and educational use.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
