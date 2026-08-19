# High-Performance Exotic Option Pricing Engine

A Python-based quantitative engine for pricing path-dependent exotic options (Asian Options) using Monte Carlo simulations and Machine Learning-enhanced variance reduction techniques (Control Variates via Linear Regression).

---

## Overview

Pricing path-dependent exotic options like Asian options analytically is intractable because the arithmetic average of log-normally distributed asset prices does not follow a log-normal distribution. 

This engine implements:
1. **Geometric Brownian Motion (GBM) Simulation**: Discrete-time stochastic simulation for asset price trajectories under risk-neutral dynamics.
2. **Standard Monte Carlo Asian Option Pricing**: Pricing arithmetic Asian call and put options and numerical Delta sensitivity estimation.
3. **ML-Enhanced Variance Reduction**: Uses Linear Regression to determine the optimal hedge coefficient for the Control Variate method, achieving significant variance reduction (>65%) without additional computational overhead.

---

## Mathematical Formulation

### 1. Stochastic Asset Dynamics (Geometric Brownian Motion)
The underlying asset price $S_t$ follows the stochastic differential equation (SDE):

$$dS_t = r S_t dt + \sigma S_t dW_t$$

Under discrete Euler-Maruyama / exact log discretization with time step $\Delta t = \frac{T}{N}$:

$$S_{t+\Delta t} = S_t \exp\left(\left(r - \frac{1}{2}\sigma^2\right)\Delta t + \sigma \sqrt{\Delta t} Z\right), \quad Z \sim \mathcal{N}(0, 1)$$

### 2. Asian Option Payoff
The arithmetic average price $\bar{S}$ over $N$ monitoring steps is:

$$\bar{S} = \frac{1}{N} \sum_{i=1}^N S_{t_i}$$

Payoffs:
- **Call Option**: $C_{Asian} = e^{-rT} \max(\bar{S} - K, 0)$
- **Put Option**: $P_{Asian} = e^{-rT} \max(K - \bar{S}, 0)$

### 3. ML-Enhanced Control Variate Method
We use a standard European option (which has a closed-form analytical Black-Scholes price $\mathbb{E}[X]$) as a control variate to estimate the Asian option price $\mathbb{E}[Y]$:

$$Y_{CV} = Y - b^* (X - \mathbb{E}[X])$$

Using Ordinary Least Squares (OLS) Linear Regression on calibration paths:

$$b^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$

---

## Project Structure

```
.
├── Simulate_GBM.py          # Stochastic simulation of asset price paths
├── Pricing_Asian_Option.py   # Standard Monte Carlo pricing & Delta sensitivity
├── ML_variance_redn.py      # ML-enhanced Control Variate pricing engine
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## Installation & Setup

### Prerequisites
- Python 3.9+
- Recommended: virtual environment

```bash
# Clone repository
git clone <your-repo-url>
cd Asian_Option_pricing_MonteCarlo

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Simulate Asset Paths
```bash
python Simulate_GBM.py
```

### 2. Standard Monte Carlo Asian Option Pricing
```bash
python Pricing_Asian_Option.py
```

### 3. ML-Enhanced Variance Reduction Pricing
```bash
python ML_variance_redn.py
```

---

## Benchmark Results

```text
--- ML-Enhanced Control Variate Pricing for an Asian CALL ---
Optimal control variate coefficient 'b' found via ML: 0.4507
Standard Monte Carlo Price: $5.7685 (Variance: 70.5012)
ML-Enhanced CV Price:       $5.5391 (Variance: 20.8114)
Variance Reduction Achieved: 70.48%

--- ML-Enhanced Control Variate Pricing for an Asian PUT ---
Optimal control variate coefficient 'b' found via ML: 0.4891
Standard Monte Carlo Price: $3.3568 (Variance: 30.6535)
ML-Enhanced CV Price:       $3.2156 (Variance: 10.4326)
Variance Reduction Achieved: 65.97%
```

---

## Author

**Ayush Kumar** ([@Ayush0130](https://github.com/Ayush0130))  
Quantitative Finance & Computational Mathematics
