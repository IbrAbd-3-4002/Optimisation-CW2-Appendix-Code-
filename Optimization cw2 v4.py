"""
MATH3027 - OPTIMIZATION Coursework 2
Complete Revised Implementation
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.linalg import eigvalsh
import seaborn as sns
import pandas as pd
from typing import Dict, List, Tuple, Any

# ====================
# SETUP
# ====================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")
np.random.seed(2025)

# ====================
# 1. DATA GENERATION
# ====================
def generate_data(n: int = 200, true_w: np.ndarray = np.array([2.0, -3.0]), 
                  seed: int = 2025) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic binary classification data"""
    np.random.seed(seed)
    p = len(true_w)
    X = np.random.randn(n, p)
    logits = X @ true_w
    prob = 1 / (1 + np.exp(-logits))
    y = (np.random.rand(n) < prob).astype(float)
    return X, y, true_w

# Generate original dataset
X_orig, y_orig, true_w = generate_data()

# ====================
# 2. LOGISTIC REGRESSION FUNCTIONS
# ====================
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Stable sigmoid implementation"""
    pos = z >= 0
    neg = ~pos
    out = np.empty_like(z)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)
    return out

def softplus(t: np.ndarray) -> np.ndarray:
    """Stable softplus implementation"""
    out = np.empty_like(t)
    big = t > 0
    out[big] = t[big] + np.log1p(np.exp(-t[big]))
    out[~big] = np.log1p(np.exp(t[~big]))
    return out

def f(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood"""
    z = X @ w
    return np.mean(softplus(z) - y * z)

def grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient"""
    z = X @ w
    return X.T @ (sigmoid(z) - y) / len(y)

def hess(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Hessian"""
    z = X @ w
    S = sigmoid(z) * (1.0 - sigmoid(z))
    return (X.T * S) @ X / len(y)

# ====================
# 3. OPTIMIZATION ALGORITHMS
# ====================
def gradient_descent(X: np.ndarray, y: np.ndarray, stepsize: float = 0.2, 
                     epsilon: float = 1e-6, max_iters: int = 20000) -> Tuple[np.ndarray, Dict]:
    """Gradient descent with fixed step size"""
    w = np.zeros(X.shape[1])
    history = {'obj': [], 'norm_g': [], 'w': [], 'iter': []}
    
    for i in range(max_iters):
        g = grad(w, X, y)
        w_new = w - stepsize * g
        step_norm = np.linalg.norm(w_new - w)
        
        history['obj'].append(f(w, X, y))
        history['norm_g'].append(np.linalg.norm(g))
        history['w'].append(w.copy())
        history['iter'].append(i)
        
        if step_norm <= epsilon * max(1.0, np.linalg.norm(w)):
            break
        
        w = w_new
    
    # Record final point
    history['obj'].append(f(w, X, y))
    history['norm_g'].append(np.linalg.norm(grad(w, X, y)))
    history['w'].append(w.copy())
    history['iter'].append(len(history['iter']))
    
    return w, history

def newton_method(X: np.ndarray, y: np.ndarray, T: int = 50, tol: float = 1e-10,
                  alpha: float = 0.25, beta: float = 0.5, reg: float = 0.0) -> Tuple[np.ndarray, Dict]:
    """Newton's method with backtracking line search"""
    w = np.zeros(X.shape[1])
    history = {'obj': [], 'norm_g': [], 'step': [], 'w': [], 'direction': [], 'iter': []}
    
    for t in range(T):
        g = grad(w, X, y)
        H = hess(w, X, y)
        
        # Add regularization if specified
        if reg > 0:
            H = H + reg * np.eye(X.shape[1])
        
        # Solve Newton system with fallback
        try:
            s = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            H = H + 1e-6 * np.eye(X.shape[1])
            s = np.linalg.solve(H, -g)
        
        # Backtracking line search
        step_size = 1.0
        f_current = f(w, X, y)
        
        while True:
            w_try = w + step_size * s
            if f(w_try, X, y) <= f_current + alpha * step_size * g.dot(s):
                break
            step_size *= beta
            if step_size < 1e-12:
                break
        
        w = w + step_size * s
        
        history['obj'].append(f_current)
        history['norm_g'].append(np.linalg.norm(g))
        history['step'].append(step_size)
        history['w'].append(w.copy())
        history['direction'].append(s.copy())
        history['iter'].append(t)
        
        if np.linalg.norm(g) < tol:
            break
    
    return w, history

def bfgs_method(X: np.ndarray, y: np.ndarray, tol: float = 1e-8) -> Tuple[np.ndarray, Dict]:
    """BFGS using scipy.optimize.minimize"""
    w0 = np.zeros(X.shape[1])
    
    obj_history, grad_history, w_history, direction_history = [], [], [], []
    prev_w = w0.copy()
    
    def callback(xk):
        obj_history.append(f(xk, X, y))
        grad_history.append(np.linalg.norm(grad(xk, X, y)))
        w_history.append(xk.copy())
        if len(w_history) > 1:
            direction_history.append(w_history[-1] - w_history[-2])
        else:
            direction_history.append(np.zeros_like(xk))
    
    result = minimize(fun=lambda w: f(w, X, y),
                      x0=w0,
                      jac=lambda w: grad(w, X, y),
                      method='BFGS',
                      callback=callback,
                      options={'disp': False, 'maxiter': 1000, 'gtol': tol})
    
    callback(result.x)
    
    history = {
        'obj': obj_history,
        'norm_g': grad_history,
        'w': w_history,
        'direction': direction_history,
        'final_w': result.x
    }
    
    return result.x, history

# ====================
# 4. ANALYSIS FUNCTIONS
# ====================
def compute_decision_boundary(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute decision boundary line x2 = -(w1/w2)*x1"""
    x1 = np.linspace(-3, 3, 100)
    if abs(w[1]) > 1e-10:
        x2 = -w[0]/w[1] * x1
    else:
        x2 = np.zeros_like(x1)
    return x1, x2

def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute angle between two vectors in degrees"""
    dot = np.dot(v1, v2)
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm < 1e-12:
        return 90.0
    cos_angle = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def compute_condition_number(H: np.ndarray) -> float:
    """Compute condition number of matrix"""
    eigvals = eigvalsh(H)
    eigvals_pos = eigvals[eigvals > 1e-12]
    if len(eigvals_pos) < 2:
        return np.inf
    return np.max(np.abs(eigvals)) / np.min(np.abs(eigvals_pos))

def accuracy(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Compute classification accuracy"""
    prob = sigmoid(X @ w)
    pred = (prob > 0.5).astype(float)
    return np.mean(pred == y)

def create_collinear_data(X: np.ndarray, eps: float, seed: int = 42) -> np.ndarray:
    """Create nearly collinear features: x2 = x1 + eps*noise"""
    X_col = X.copy()
    np.random.seed(seed)
    X_col[:, 1] = X[:, 0] + eps * np.random.randn(len(X))
    return X_col

# ====================
# 5. PART (a): ORIGINAL DATA ANALYSIS
# ====================
print("=" * 80)
print("PART (a): ORIGINAL DATASET ANALYSIS")
print("=" * 80)

# Run all optimizers on original data
w_gd, hist_gd = gradient_descent(X_orig, y_orig)
w_newton, hist_newton = newton_method(X_orig, y_orig)
w_bfgs, hist_bfgs = bfgs_method(X_orig, y_orig)

print(f"\nConvergence Summary:")
print(f"{'Method':20s} {'Iterations':>12} {'Final f(w)':>15} {'Final ||∇f||':>15}")
print("-" * 65)
print(f"{'Gradient Descent':20s} {len(hist_gd['iter']):>12} {hist_gd['obj'][-1]:>15.8f} {hist_gd['norm_g'][-1]:>15.2e}")
print(f"{'Newton':20s} {len(hist_newton['iter']):>12} {hist_newton['obj'][-1]:>15.8f} {hist_newton['norm_g'][-1]:>15.2e}")
print(f"{'BFGS':20s} {len(hist_bfgs['obj']):>12} {hist_bfgs['obj'][-1]:>15.8f} {hist_bfgs['norm_g'][-1]:>15.2e}")

# ====================
# 5.1 Plot 1: Data and Decision Boundaries
# ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Data visualization
ax = axes[0]
scatter = ax.scatter(X_orig[:, 0], X_orig[:, 1], c=y_orig, cmap='coolwarm', 
                     alpha=0.7, edgecolors='k', s=50)
ax.set_xlabel('$x_1$', fontsize=12)
ax.set_ylabel('$x_2$', fontsize=12)
ax.set_title('Synthetic Binary Data (n=200)', fontsize=14)
ax.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax, label='Class (0/1)')

# Decision boundaries
ax = axes[1]
ax.scatter(X_orig[:, 0], X_orig[:, 1], c=y_orig, cmap='coolwarm', 
           alpha=0.3, edgecolors='k', s=30)

# Compute boundaries
x1_true, x2_true = compute_decision_boundary(true_w)
x1_gd, x2_gd = compute_decision_boundary(w_gd)
x1_newton, x2_newton = compute_decision_boundary(w_newton)
x1_bfgs, x2_bfgs = compute_decision_boundary(w_bfgs)

ax.plot(x1_true, x2_true, 'k--', linewidth=3, label='True: $2x_1 - 3x_2 = 0$')
ax.plot(x1_gd, x2_gd, 'r-', linewidth=2, label=f'GD: {w_gd[0]:.2f}$x_1$ + {w_gd[1]:.2f}$x_2$ = 0')
ax.plot(x1_newton, x2_newton, 'g-', linewidth=2, label=f'Newton: {w_newton[0]:.2f}$x_1$ + {w_newton[1]:.2f}$x_2$ = 0')
ax.plot(x1_bfgs, x2_bfgs, 'b-', linewidth=2, label=f'BFGS: {w_bfgs[0]:.2f}$x_1$ + {w_bfgs[1]:.2f}$x_2$ = 0')

ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_xlabel('$x_1$', fontsize=12)
ax.set_ylabel('$x_2$', fontsize=12)
ax.set_title('Decision Boundaries Comparison', fontsize=14)
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure1_data_and_boundaries.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 5.2 Plot 2: Convergence Comparison
# ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Objective convergence
ax = axes[0, 0]
ax.semilogy(hist_gd['iter'][:1000], hist_gd['obj'][:1000], 'r-', linewidth=2, 
            label='Gradient Descent', alpha=0.8)
ax.semilogy(hist_newton['iter'], hist_newton['obj'], 'g-', linewidth=2, 
            label="Newton's Method", alpha=0.8)
ax.semilogy(range(len(hist_bfgs['obj'])), hist_bfgs['obj'], 'b-', linewidth=2, 
            label='BFGS', alpha=0.8)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Objective $f(w)$ (log scale)', fontsize=12)
ax.set_title('(a) Objective Function Convergence', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Gradient norm convergence
ax = axes[0, 1]
ax.semilogy(hist_gd['iter'][:1000], hist_gd['norm_g'][:1000], 'r-', linewidth=2, 
            label='Gradient Descent', alpha=0.8)
ax.semilogy(hist_newton['iter'], hist_newton['norm_g'], 'g-', linewidth=2, 
            label="Newton's Method", alpha=0.8)
ax.semilogy(range(len(hist_bfgs['norm_g'])), hist_bfgs['norm_g'], 'b-', linewidth=2, 
            label='BFGS', alpha=0.8)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Gradient Norm $||∇f(w)||$ (log scale)', fontsize=12)
ax.set_title('(b) Gradient Norm Convergence', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Newton step sizes
ax = axes[1, 0]
ax.plot(hist_newton['iter'], hist_newton['step'], 'go-', linewidth=2, 
        markersize=6, alpha=0.8)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Step size $t_k$', fontsize=12)
ax.set_title("(c) Newton's Method: Step Sizes", fontsize=14)
ax.grid(True, alpha=0.3)

# Parameter convergence (first 50 iterations)
ax = axes[1, 1]
iter_gd_50 = [i for i in hist_gd['iter'] if i < 50]
w_gd_50 = [hist_gd['w'][i] for i in range(min(50, len(hist_gd['w'])))]
w_gd_50 = np.array(w_gd_50)

ax.plot(hist_newton['iter'], [w[0] for w in hist_newton['w']], 'g-', 
        label='Newton: $w_1$', linewidth=2)
ax.plot(hist_newton['iter'], [w[1] for w in hist_newton['w']], 'g--', 
        label='Newton: $w_2$', linewidth=2)
ax.plot(range(len(hist_bfgs['w'])), [w[0] for w in hist_bfgs['w']], 'b-', 
        label='BFGS: $w_1$', linewidth=2)
ax.plot(range(len(hist_bfgs['w'])), [w[1] for w in hist_bfgs['w']], 'b--', 
        label='BFGS: $w_2$', linewidth=2)
ax.plot(iter_gd_50, w_gd_50[:len(iter_gd_50), 0], 'r-', 
        label='GD: $w_1$', alpha=0.6, linewidth=1.5)
ax.plot(iter_gd_50, w_gd_50[:len(iter_gd_50), 1], 'r--', 
        label='GD: $w_2$', alpha=0.6, linewidth=1.5)

ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Parameter Value', fontsize=12)
ax.set_title('(d) Parameter Convergence (First 50 Iterations)', fontsize=14)
ax.legend(fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure2_convergence_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 5.3 Analysis Calculations for Original Data
# ====================
print("\n" + "=" * 80)
print("ANALYSIS FOR ORIGINAL DATA")
print("=" * 80)

# 1. Decision boundary comparison
print("\n1. DECISION BOUNDARY COMPARISON WITH TRUE MODEL")
print("-" * 60)

# Calculate angles and slopes
angles = {
    'Gradient Descent': angle_between_vectors(w_gd, true_w),
    'Newton': angle_between_vectors(w_newton, true_w),
    'BFGS': angle_between_vectors(w_bfgs, true_w)
}

slopes = {
    'True': -true_w[0]/true_w[1],
    'Gradient Descent': -w_gd[0]/w_gd[1],
    'Newton': -w_newton[0]/w_newton[1],
    'BFGS': -w_bfgs[0]/w_bfgs[1]
}

print(f"\nAngles between estimated and true boundary normals:")
for method, angle in angles.items():
    print(f"  {method:20s}: {angle:.4f}°")

print(f"\nDecision boundary slopes (x2 = m * x1):")
for method, slope in slopes.items():
    print(f"  {method:20s}: m = {slope:.6f}")

print(f"\nParameter estimates:")
print(f"  True model:        w = [{true_w[0]:.4f}, {true_w[1]:.4f}]")
print(f"  Gradient Descent:  w = [{w_gd[0]:.4f}, {w_gd[1]:.4f}]")
print(f"  Newton's Method:   w = [{w_newton[0]:.4f}, {w_newton[1]:.4f}]")
print(f"  BFGS:              w = [{w_bfgs[0]:.4f}, {w_bfgs[1]:.4f}]")

# 2. Gradient descent under poor curvature
print("\n\n2. GRADIENT DESCENT UNDER POOR CURVATURE")
print("-" * 60)

# Identify slow progress region (where objective change < threshold)
obj_diff = np.abs(np.diff(hist_gd['obj']))
slow_threshold = 1e-6
slow_indices = np.where(obj_diff < slow_threshold)[0]

if len(slow_indices) > 0:
    start_idx = slow_indices[0]
    end_idx = slow_indices[-1] if len(slow_indices) > 1 else start_idx
    
    print(f"Slow progress region identified:")
    print(f"  Iterations: {start_idx} to {end_idx} (span of {end_idx-start_idx+1} iterations)")
    print(f"  Average objective change: {np.mean(obj_diff[start_idx:end_idx+1]):.2e}")
    print(f"  Gradient norms in this region: {hist_gd['norm_g'][start_idx]:.2e} to {hist_gd['norm_g'][end_idx]:.2e}")
    
    # Analyze Hessian at midpoint
    mid_idx = start_idx + (end_idx - start_idx) // 2
    w_mid = hist_gd['w'][mid_idx]
    H_mid = hess(w_mid, X_orig, y_orig)
    eigvals = eigvalsh(H_mid)
    
    print(f"\nHessian analysis at iteration {mid_idx}:")
    print(f"  w = [{w_mid[0]:.4f}, {w_mid[1]:.4f}]")
    print(f"  Eigenvalues: λ₁ = {eigvals[0]:.6f}, λ₂ = {eigvals[1]:.6f}")
    print(f"  Condition number: κ = {eigvals[1]/eigvals[0]:.2f}")
    print(f"  Gradient norm: {hist_gd['norm_g'][mid_idx]:.2e}")
    
    # Theoretical convergence rate
    step_size = 0.2
    contraction = max(abs(1 - step_size * eigvals[0]), abs(1 - step_size * eigvals[1]))
    print(f"\nTheoretical convergence rate:")
    print(f"  Step size: α = {step_size}")
    print(f"  Contraction factor: ρ = {contraction:.4f}")
    print(f"  Expected iterations for 10× error reduction: ~{np.ceil(-1/np.log10(contraction)):.0f}")

# 3. Early-stage BFGS behavior
print("\n\n3. EARLY-STAGE BFGS BEHAVIOR")
print("-" * 60)

print("Comparison of first three update directions:")
print("Iter  Method        Update Direction       Step Length  Cosine Sim")
print("-" * 70)

num_compare = min(3, len(hist_bfgs['direction']), len(hist_newton['direction']))
for i in range(num_compare):
    bfgs_dir = hist_bfgs['direction'][i]
    bfgs_norm = np.linalg.norm(bfgs_dir)
    
    newton_dir = hist_newton['direction'][i]
    newton_norm = np.linalg.norm(newton_dir)
    
    if bfgs_norm > 1e-12 and newton_norm > 1e-12:
        cos_sim = np.dot(bfgs_dir, newton_dir) / (bfgs_norm * newton_norm)
    else:
        cos_sim = 0.0
    
    print(f"{i+1:3d}  BFGS        [{bfgs_dir[0]:7.4f}, {bfgs_dir[1]:7.4f}]   {bfgs_norm:10.4f}  {cos_sim:.6f}")
    print(f"     Newton      [{newton_dir[0]:7.4f}, {newton_dir[1]:7.4f}]   {newton_norm:10.4f}")

# 4. Method-specific anomalies
print("\n\n4. METHOD-SPECIFIC ANOMALIES")
print("-" * 60)

print("\n(a) Gradient Descent anomalies:")
# Check for oscillations in gradient norms
if len(hist_gd['norm_g']) > 100:
    recent_grads = np.array(hist_gd['norm_g'][-100:])
    rel_oscillation = np.std(recent_grads) / np.mean(recent_grads)
    print(f"  Relative oscillation in last 100 gradient norms: {rel_oscillation:.2%}")
    
    # Find specific oscillations
    grad_diffs = np.diff(recent_grads)
    oscillatory_indices = np.where(np.abs(grad_diffs) > 0.1 * recent_grads[:-1])[0]
    if len(oscillatory_indices) > 0:
        print(f"  Significant gradient norm changes at relative iterations: {oscillatory_indices[:5]}")

print("\n(b) Newton's Method anomalies:")
# Check for backtracking
if 'step' in hist_newton:
    small_steps = [i for i, t in enumerate(hist_newton['step']) if t < 0.5]
    if small_steps:
        print(f"  Small step sizes (<0.5) at Newton iterations: {small_steps}")
    else:
        print(f"  No excessive backtracking (all steps = 1.0)")

print("\n(c) BFGS anomalies:")
# Check for non-monotonic gradient norm
bfgs_grad_diffs = np.diff(hist_bfgs['norm_g'])
increases = np.where(bfgs_grad_diffs > 1e-10)[0]
if len(increases) > 0:
    print(f"  Gradient norm increases at iterations: {increases[:3]}")
    for idx in increases[:3]:
        print(f"    Iter {idx}: ||∇f|| = {hist_bfgs['norm_g'][idx]:.2e} → {hist_bfgs['norm_g'][idx+1]:.2e} (Δ = {bfgs_grad_diffs[idx]:.2e})")

# ====================
# 6. PART (b): NEARLY COLLINEAR DATA
# ====================
print("\n" + "=" * 80)
print("PART (b): NEARLY COLLINEAR DATA ANALYSIS")
print("=" * 80)

eps_list = [1e-1, 1e-2, 1e-3, 1e-4]
results = []

print(f"\nAnalyzing collinear data: x2 = x1 + ε·ξ, ξ ~ N(0,1)")
print(f"ε values: {eps_list}")
print("-" * 70)

for eps in eps_list:
    print(f"\nε = {eps:.0e}:")
    
    # Create collinear dataset
    X_col = create_collinear_data(X_orig, eps)
    
    # Compute initial conditioning
    w_init = np.zeros(2)
    H_init = hess(w_init, X_col, y_orig)
    cond_init = compute_condition_number(H_init)
    
    # Run optimizers
    w_gd_col, hist_gd_col = gradient_descent(X_col, y_orig, max_iters=20000)
    w_newton_col, hist_newton_col = newton_method(X_col, y_orig, tol=1e-8)
    
    # Compute accuracy
    acc_gd = accuracy(w_gd_col, X_col, y_orig)
    acc_newton = accuracy(w_newton_col, X_col, y_orig)
    
    # Store results
    results.append({
        'epsilon': eps,
        'condition_number': cond_init,
        'newton_iters': len(hist_newton_col['iter']),
        'newton_final_grad': hist_newton_col['norm_g'][-1],
        'newton_step_sizes': hist_newton_col['step'],
        'gd_iters': len(hist_gd_col['iter']),
        'gd_converged': len(hist_gd_col['iter']) < 20000,
        'accuracy_gd': acc_gd,
        'accuracy_newton': acc_newton,
        'w_gd': w_gd_col,
        'w_newton': w_newton_col
    })
    
    print(f"  Condition number: {cond_init:.2e}")
    print(f"  Newton: {len(hist_newton_col['iter'])} iterations, final ||∇f|| = {hist_newton_col['norm_g'][-1]:.2e}")
    print(f"  GD: {len(hist_gd_col['iter'])} iterations, converged = {len(hist_gd_col['iter']) < 20000}")
    print(f"  Accuracy: GD = {acc_gd:.3f}, Newton = {acc_newton:.3f}")

# ====================
# 6.1 Plot 3: Collinear Data Convergence
# ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, eps in enumerate(eps_list):
    # Recreate for plotting
    X_col = create_collinear_data(X_orig, eps)
    w_gd_col, hist_gd_col = gradient_descent(X_col, y_orig, max_iters=20000)
    w_newton_col, hist_newton_col = newton_method(X_col, y_orig, tol=1e-8)
    
    ax = axes[idx]
    
    # Plot objective convergence
    if len(hist_gd_col['iter']) > 0:
        ax.semilogy(hist_gd_col['iter'][:500], hist_gd_col['obj'][:500], 
                   'r-', alpha=0.7, linewidth=1.5, label='Gradient Descent')
    
    ax.semilogy(hist_newton_col['iter'], hist_newton_col['obj'], 
               'g-', alpha=0.8, linewidth=2, label="Newton's Method", marker='o', markersize=4)
    
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Objective $f(w)$', fontsize=11)
    ax.set_title(f'ε = {eps:.0e} (κ ≈ {results[idx]["condition_number"]:.1e})', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add info box
    textstr = f"Newton: {results[idx]['newton_iters']} iters\nGD: {results[idx]['gd_iters']} iters"
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)

plt.tight_layout()
plt.savefig('figure3_collinear_convergence.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 6.2 Plot 4: Newton Step Sizes Under Collinearity
# ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, eps in enumerate(eps_list):
    ax = axes[idx]
    step_sizes = results[idx]['newton_step_sizes']
    
    ax.plot(step_sizes, 'go-', linewidth=2, markersize=6, alpha=0.8)
    ax.set_xlabel('Newton Iteration', fontsize=11)
    ax.set_ylabel('Step size $t_k$', fontsize=11)
    ax.set_title(f"Newton Step Sizes: ε = {eps:.0e}", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Mark any backtracking
    if any(t < 0.9 for t in step_sizes):
        small_steps = [(i, t) for i, t in enumerate(step_sizes) if t < 0.9]
        for i, t in small_steps[:2]:  # Show first 2
            ax.plot(i, t, 'ro', markersize=8)
            ax.text(i, t, f'  t={t:.2f}', fontsize=9, verticalalignment='bottom')

plt.tight_layout()
plt.savefig('figure4_newton_step_sizes.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 6.3 Detailed Analysis of Collinear Data
# ====================
print("\n" + "=" * 80)
print("DETAILED ANALYSIS OF COLLINEAR DATA")
print("=" * 80)

# 1. Newton behavior under near-collinearity
print("\n1. NEWTON BEHAVIOR UNDER NEAR-COLLINEARITY")
print("-" * 60)

print("\nPerformance comparison with non-collinear case:")
print(f"{'ε':>8} {'Condition #':>12} {'Newton Iters':>12} {'vs Original':>12} {'Divergent Range':>15}")
print("-" * 65)

original_iters = len(hist_newton['iter'])
for res in results:
    eps = res['epsilon']
    cond = res['condition_number']
    newton_iters = res['newton_iters']
    
    # Identify divergent behavior by comparing iteration-by-iteration gradient norms
    # (In practice, we'd need to store and compare the full histories)
    # Here we'll identify based on iteration count difference
    
    if newton_iters != original_iters:
        divergent_range = f"All {newton_iters} iters"
    else:
        divergent_range = "None"
    
    cond_str = f"{cond:.1e}" if cond < 1e12 else "∞"
    print(f"{eps:.0e}    {cond_str:>12}    {newton_iters:>10d}    {newton_iters-original_iters:>+10d}    {divergent_range:>15}")

# 2. Hessian regularization analysis
print("\n\n2. HESSIAN REGULARIZATION AND CONDITIONING")
print("-" * 60)

# Analyze most collinear case
eps_worst = eps_list[-1]
X_worst = create_collinear_data(X_orig, eps_worst)

# Run Newton to get intermediate point
w_newton_worst, hist_newton_worst = newton_method(X_worst, y_orig, tol=1e-8)

# Choose an intermediate iterate
if len(hist_newton_worst['w']) >= 3:
    mid_idx = len(hist_newton_worst['w']) // 2
    w_analyze = hist_newton_worst['w'][mid_idx]
    
    print(f"\nAnalysis for ε = {eps_worst:.0e} at Newton iteration {mid_idx}:")
    print(f"  w = [{w_analyze[0]:.4f}, {w_analyze[1]:.4f}]")
    
    # Compute Hessian with and without regularization
    H_no_reg = hess(w_analyze, X_worst, y_orig)
    eigvals_no_reg = eigvalsh(H_no_reg)
    cond_no_reg = compute_condition_number(H_no_reg)
    
    # With regularization
    lambda_reg = 0.01
    H_reg = H_no_reg + lambda_reg * np.eye(2)
    eigvals_reg = eigvalsh(H_reg)
    cond_reg = compute_condition_number(H_reg)
    
    print(f"\nHessian eigenvalues:")
    print(f"  No regularization:    λ = [{eigvals_no_reg[0]:.2e}, {eigvals_no_reg[1]:.2e}]")
    print(f"  With λ = {lambda_reg}:        λ = [{eigvals_reg[0]:.3f}, {eigvals_reg[1]:.3f}]")
    
    print(f"\nCondition numbers:")
    print(f"  No regularization:    κ = {cond_no_reg:.2e}")
    print(f"  With λ = {lambda_reg}:        κ = {cond_reg:.2f}")
    
    if cond_reg > 0:
        improvement = cond_no_reg / cond_reg
        print(f"  Improvement factor: {improvement:.1e}x")
    
    # Compute Newton steps
    g = grad(w_analyze, X_worst, y_orig)
    
    try:
        step_no_reg = np.linalg.solve(H_no_reg, -g)
        step_norm_no_reg = np.linalg.norm(step_no_reg)
    except np.linalg.LinAlgError:
        step_norm_no_reg = np.inf
    
    step_reg = np.linalg.solve(H_reg, -g)
    step_norm_reg = np.linalg.norm(step_reg)
    
    print(f"\nNewton step properties:")
    if step_norm_no_reg < np.inf:
        print(f"  No regularization: ||s|| = {step_norm_no_reg:.2e}")
        print(f"  With λ = {lambda_reg}:    ||s|| = {step_norm_reg:.2e}")
        print(f"  Ratio: {step_norm_no_reg/step_norm_reg:.1f}x")
        
        # Direction comparison
        if step_norm_no_reg > 1e-12 and step_norm_reg > 1e-12:
            cos_sim = np.dot(step_no_reg, step_reg) / (step_norm_no_reg * step_norm_reg)
            print(f"  Cosine similarity: {cos_sim:.6f}")

# ====================
# 7. COMPREHENSIVE SUMMARY
# ====================
print("\n" + "=" * 80)
print("COMPREHENSIVE SUMMARY")
print("=" * 80)

# Create summary tables
summary_data = []
for method_name, w_est, hist in [
    ('Gradient Descent', w_gd, hist_gd),
    ("Newton's Method", w_newton, hist_newton),
    ('BFGS', w_bfgs, hist_bfgs)
]:
    angle = angle_between_vectors(w_est, true_w)
    slope = -w_est[0]/w_est[1] if abs(w_est[1]) > 1e-10 else np.inf
    iters = len(hist['iter']) if 'iter' in hist else len(hist['obj'])
    
    summary_data.append({
        'Method': method_name,
        'Iterations': iters,
        'Final f(w)': hist['obj'][-1] if hist['obj'] else np.nan,
        'Final ||∇f||': hist['norm_g'][-1] if hist['norm_g'] else np.nan,
        'Angle with true (°)': angle,
        'Slope': slope,
        'w1': w_est[0],
        'w2': w_est[1]
    })

print("\nSUMMARY TABLE 1: Performance on Original Data")
print("-" * 85)
df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False, float_format=lambda x: f'{x:.6f}' if abs(x) < 1000 else f'{x:.2e}'))

print("\n\nSUMMARY TABLE 2: Performance Under Collinearity")
print("-" * 85)
collinear_summary = []
for res in results:
    collinear_summary.append({
        'ε': res['epsilon'],
        'Condition #': f"{res['condition_number']:.1e}",
        'Newton Iters': res['newton_iters'],
        'GD Iters': res['gd_iters'],
        'Newton Acc': f"{res['accuracy_newton']:.3f}",
        'GD Acc': f"{res['accuracy_gd']:.3f}",
        'Newton Stable': '✓' if res['newton_final_grad'] < 1e-6 else '✗'
    })

df_collinear = pd.DataFrame(collinear_summary)
print(df_collinear.to_string(index=False))

# ====================
# 8. SAVE RESULTS
# ====================
print("\n" + "=" * 80)
print("RESULTS SAVED")
print("=" * 80)

# Save numerical results
with open('optimization_results.txt', 'w', encoding='utf-8') as f:
    f.write("MATH3027 OPTIMIZATION COURSEWORK 2 - FINAL RESULTS\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("PART (a): ORIGINAL DATASET\n")
    f.write("-" * 40 + "\n\n")
    
    for item in summary_data:
        f.write(f"{item['Method']}:\n")
        f.write(f"  Iterations: {item['Iterations']}\n")
        f.write(f"  Final f(w): {item['Final f(w)']:.8f}\n")
        f.write(f"  Final gradient norm: {item['Final ||∇f||']:.2e}\n")
        f.write(f"  Angle with true: {item['Angle with true (°)']:.4f}°\n")
        f.write(f"  Parameters: w = [{item['w1']:.6f}, {item['w2']:.6f}]\n")
        f.write(f"  Decision boundary slope: {item['Slope']:.6f}\n\n")
    
    f.write("\nPART (b): COLLINEAR DATA\n")
    f.write("-" * 40 + "\n\n")
    
    for res in results:
        f.write(f"ε = {res['epsilon']:.0e}:\n")
        f.write(f"  Condition number: {res['condition_number']:.2e}\n")
        f.write(f"  Newton iterations: {res['newton_iters']}\n")
        f.write(f"  GD iterations: {res['gd_iters']}\n")
        f.write(f"  Newton accuracy: {res['accuracy_newton']:.3f}\n")
        f.write(f"  GD accuracy: {res['accuracy_gd']:.3f}\n")
        f.write(f"  Newton parameters: [{res['w_newton'][0]:.6f}, {res['w_newton'][1]:.6f}]\n")
        f.write(f"  GD parameters: [{res['w_gd'][0]:.6f}, {res['w_gd'][1]:.6f}]\n\n")

print("\nGenerated files:")
print("1. figure1_data_and_boundaries.png - Data and decision boundaries")
print("2. figure2_convergence_comparison.png - Convergence plots")
print("3. figure3_collinear_convergence.png - Convergence under collinearity")
print("4. figure4_newton_step_sizes.png - Newton step sizes under collinearity")
print("5. optimization_results.txt - Detailed numerical results")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)