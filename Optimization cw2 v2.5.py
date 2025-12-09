import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.linalg import eigvalsh
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ====================
# 1. DATA GENERATION
# ====================

np.random.seed(2025)
n, p = 200, 2
X = np.random.randn(n, p)
true_w = np.array([2.0, -3.0])
logits = X @ true_w
prob = 1 / (1 + np.exp(-logits))
y = (np.random.rand(n) < prob).astype(float)

# Plot original data
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7, edgecolors='k')
plt.title("Synthetic Binary Data")
plt.xlabel("x1")
plt.ylabel("x2")
plt.colorbar(label='Class')
plt.savefig('data_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 2. HELPER FUNCTIONS
# ====================

def sigmoid(z):
    """Stable sigmoid implementation"""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)
    return out

def softplus(t):
    """Stable softplus implementation"""
    out = np.empty_like(t)
    big = t > 0
    out[big] = t[big] + np.log1p(np.exp(-t[big]))
    out[~big] = np.log1p(np.exp(t[~big]))
    return out

def f(w, X, y):
    """Negative log-likelihood"""
    z = X @ w
    return np.mean(softplus(z) - y * z)

def grad(w, X, y):
    """Gradient"""
    z = X @ w
    return X.T @ (sigmoid(z) - y) / len(y)

def hess(w, X, y):
    """Hessian"""
    z = X @ w
    S = sigmoid(z) * (1.0 - sigmoid(z))
    return (X.T * S) @ X / len(y)

def compute_decision_boundary(w, X_range=(-3, 3)):
    """Compute decision boundary line for 2D"""
    x1 = np.linspace(X_range[0], X_range[1], 100)
    if abs(w[1]) > 1e-10:  # Avoid division by zero
        x2 = -w[0]/w[1] * x1
    else:
        x2 = np.zeros_like(x1)
    return x1, x2

# ====================
# 3. OPTIMIZATION METHODS
# ====================

def gradient_descent_logistic(X, y, stepsize=0.2, epsilon=1e-6, max_iters=20000):
    """Gradient descent with fixed step size"""
    w = np.zeros(X.shape[1])
    history = {'obj': [], 'norm_g': [], 'w': []}
    
    for i in range(max_iters):
        g = grad(w, X, y)
        w_new = w - stepsize * g
        
        history['obj'].append(f(w, X, y))
        history['norm_g'].append(np.linalg.norm(g))
        history['w'].append(w.copy())
        
        if np.linalg.norm(w_new - w) <= epsilon * max(1.0, np.linalg.norm(w)):
            w = w_new
            break
        
        w = w_new
    
    history['w'].append(w.copy())
    return w, history

def newton_method(X, y, T=50, tol=1e-10, alpha=0.25, beta=0.5, reg=0.0):
    """Newton's method with backtracking line search"""
    w = np.zeros(X.shape[1])
    history = {'obj': [], 'norm_g': [], 'step': [], 'w': [], 'direction': []}
    
    for t in range(T):
        g = grad(w, X, y)
        H = hess(w, X, y)
        
        if reg > 0:
            H = H + reg * np.eye(X.shape[1])
        
        try:
            s = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            # Regularize if singular
            H_reg = H + 1e-6 * np.eye(X.shape[1])
            s = np.linalg.solve(H_reg, -g)
        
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
        
        if np.linalg.norm(g) < tol:
            break
    
    return w, history

def bfgs_method(X, y, tol=1e-8):
    """BFGS using scipy.optimize.minimize"""
    w0 = np.zeros(X.shape[1])
    
    # Define the objective function properly
    def objective_func(w):
        return f(w, X, y)
    
    # Define the gradient function properly
    def gradient_func(w):
        return grad(w, X, y)
    
    # Track history
    obj_history = []
    grad_history = []
    w_history = []
    
    def callback(w):
        obj_history.append(f(w, X, y))
        grad_history.append(np.linalg.norm(grad(w, X, y)))
        w_history.append(w.copy())
    
    # Use a simpler approach with explicit function definitions
    result = minimize(fun=objective_func,
                      x0=w0,
                      method='BFGS',
                      jac=gradient_func,
                      tol=tol,
                      callback=callback,
                      options={'disp': True, 'maxiter': 1000})
    
    history = {
        'obj': obj_history,
        'norm_g': grad_history,
        'w': w_history,
        'final_w': result.x
    }
    
    return result.x, history

# ====================
# 4. PART (a): OPTIMIZATION AND PLOTS
# ====================

print("=" * 60)
print("PART (a): OPTIMIZATION ON ORIGINAL DATA")
print("=" * 60)

# Run all three methods
print("Running Gradient Descent...")
w_gd, hist_gd = gradient_descent_logistic(X, y, stepsize=0.2)
print("Running Newton's Method...")
w_newton, hist_newton = newton_method(X, y, T=50, tol=1e-10)
print("Running BFGS...")
w_bfgs, hist_bfgs = bfgs_method(X, y, tol=1e-8)

print(f"\nGradient Descent: {len(hist_gd['obj'])} iterations, w = {w_gd}")
print(f"Newton's Method: {len(hist_newton['obj'])} iterations, w = {w_newton}")
print(f"BFGS: {len(hist_bfgs['obj'])} iterations, w = {w_bfgs}")
print(f"True w: {true_w}")

# Plot decision boundaries
plt.figure(figsize=(10, 8))

# Plot data
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.5, edgecolors='k', label='Data')

# Plot true boundary
x1_true, x2_true = compute_decision_boundary(true_w)
plt.plot(x1_true, x2_true, 'k--', linewidth=3, label='True boundary')

# Plot estimated boundaries
x1_gd, x2_gd = compute_decision_boundary(w_gd)
x1_newton, x2_newton = compute_decision_boundary(w_newton)
x1_bfgs, x2_bfgs = compute_decision_boundary(w_bfgs)

plt.plot(x1_gd, x2_gd, 'r-', linewidth=2, label='Gradient Descent')
plt.plot(x1_newton, x2_newton, 'g-', linewidth=2, label="Newton's Method")
plt.plot(x1_bfgs, x2_bfgs, 'b-', linewidth=2, label='BFGS')

plt.xlim(-3, 3)
plt.ylim(-3, 3)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Decision Boundaries Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('decision_boundaries.png', dpi=300, bbox_inches='tight')
plt.show()

# Plot convergence
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Objective plot
ax1 = axes[0]
ax1.semilogy(hist_gd['obj'], 'r-', label='Gradient Descent', alpha=0.8)
ax1.semilogy(hist_newton['obj'], 'g-', label="Newton's Method", alpha=0.8)
ax1.semilogy(hist_bfgs['obj'], 'b-', label='BFGS', alpha=0.8)
ax1.set_xlabel('Iteration')
ax1.set_ylabel('Objective (log scale)')
ax1.set_title('Convergence: Objective Function')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Gradient norm plot
ax2 = axes[1]
ax2.semilogy(hist_gd['norm_g'], 'r-', label='Gradient Descent', alpha=0.8)
ax2.semilogy(hist_newton['norm_g'], 'g-', label="Newton's Method", alpha=0.8)
ax2.semilogy(hist_bfgs['norm_g'], 'b-', label='BFGS', alpha=0.8)
ax2.set_xlabel('Iteration')
ax2.set_ylabel('Gradient Norm (log scale)')
ax2.set_title('Convergence: Gradient Norm')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('convergence_plots.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 5. PART (b): NEARLY COLLINEAR DATA
# ====================

print("\n" + "=" * 60)
print("PART (b): NEARLY COLLINEAR DATA ANALYSIS")
print("=" * 60)

eps_list = [1e-1, 1e-2, 1e-3, 1e-4]
results = []

for eps in eps_list:
    print(f"\nAnalyzing ε = {eps}")
    
    # Create nearly collinear data
    X_col = X.copy()
    X_col[:, 1] = X[:, 0] + eps * np.random.randn(n)
    
    # Compute Hessian condition number
    w_init = np.zeros(p)
    H = hess(w_init, X_col, y)
    eigvals = eigvalsh(H)
    # Filter out very small eigenvalues
    eigvals_positive = eigvals[eigvals > 1e-12]
    if len(eigvals_positive) > 0:
        cond_number = np.max(np.abs(eigvals)) / np.min(np.abs(eigvals_positive))
    else:
        cond_number = np.inf
    
    # Run optimizers
    print("  Running Gradient Descent...")
    w_gd_col, hist_gd_col = gradient_descent_logistic(X_col, y, stepsize=0.2, max_iters=20000)
    print("  Running Newton's Method...")
    w_newton_col, hist_newton_col = newton_method(X_col, y, T=50, tol=1e-8)
    
    # Compute accuracy
    def accuracy(w, X, y):
        prob_pred = sigmoid(X @ w)
        y_pred = (prob_pred > 0.5).astype(float)
        return np.mean(y_pred == y)
    
    acc_gd = accuracy(w_gd_col, X_col, y)
    acc_newton = accuracy(w_newton_col, X_col, y)
    
    results.append({
        'epsilon': eps,
        'condition_number': cond_number,
        'newton_iterations': len(hist_newton_col['obj']),
        'gd_iterations': len(hist_gd_col['obj']),
        'accuracy_gd': acc_gd,
        'accuracy_newton': acc_newton,
        'w_gd': w_gd_col,
        'w_newton': w_newton_col,
        'newton_stability': 'stable' if len(hist_newton_col['obj']) < 20 else 'unstable'
    })
    
    print(f"  Condition number: {cond_number:.2e}")
    print(f"  Newton iterations: {len(hist_newton_col['obj'])} ({'stable' if len(hist_newton_col['obj']) < 20 else 'unstable'})")
    print(f"  GD iterations: {len(hist_gd_col['obj'])}")
    print(f"  Accuracy: GD={acc_gd:.3f}, Newton={acc_newton:.3f}")

# Plot results for collinear data
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()  # Flatten for easier indexing

for idx, eps in enumerate(eps_list):
    # Create collinear data for this epsilon
    X_col = X.copy()
    X_col[:, 1] = X[:, 0] + eps * np.random.randn(n)
    
    # Run both methods
    w_gd_col, hist_gd_col = gradient_descent_logistic(X_col, y, stepsize=0.2, max_iters=20000)
    w_newton_col, hist_newton_col = newton_method(X_col, y, T=50, tol=1e-8)
    
    # Plot convergence
    ax = axes[idx]
    ax.semilogy(hist_gd_col['obj'][:500], 'r-', label='GD', alpha=0.7)
    ax.semilogy(hist_newton_col['obj'], 'g-', label='Newton', alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Objective')
    ax.set_title(f'ε = {eps:.0e}, Cond = {results[idx]["condition_number"]:.2e}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('collinear_convergence.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================
# 6. ANALYSIS CALCULATIONS
# ====================

print("\n" + "=" * 60)
print("ANALYSIS CALCULATIONS")
print("=" * 60)

# 1. Angle between estimated and true boundary
def angle_between_vectors(v1, v2):
    """Compute angle between two vectors in degrees"""
    dot_product = np.dot(v1, v2)
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    # Handle zero vectors
    if norm_product < 1e-12:
        return 90.0  # Perpendicular by default
    cos_angle = dot_product / norm_product
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Ensure within valid range
    return np.degrees(np.arccos(cos_angle))

angle_gd = angle_between_vectors(w_gd, true_w)
angle_newton = angle_between_vectors(w_newton, true_w)
angle_bfgs = angle_between_vectors(w_bfgs, true_w)

print(f"1. Angle with true boundary:")
print(f"   GD: {angle_gd:.4f}°")
print(f"   Newton: {angle_newton:.4f}°")
print(f"   BFGS: {angle_bfgs:.4f}°")

# 2. Hessian spectrum analysis
w_mid = np.array([0.5, -0.5])  # Representative point
H_mid = hess(w_mid, X, y)
eigvals_H = eigvalsh(H_mid)
print(f"\n2. Hessian eigenvalues at w={w_mid}:")
print(f"   λ_min = {eigvals_H[0]:.6f}, λ_max = {eigvals_H[1]:.6f}")
if eigvals_H[0] > 1e-12:
    print(f"   Condition number = {eigvals_H[1]/eigvals_H[0]:.2f}")
else:
    print(f"   Condition number = ∞ (near singular)")

# 3. BFGS early directions vs Newton
print("\n3. Early update directions comparison:")
print("   Iteration  BFGS Direction        Newton Direction     Cosine Similarity")
print("   " + "-" * 60)

# Ensure we have enough iterations
num_comparisons = min(3, len(hist_bfgs['w'])-1, len(hist_newton['direction']))
for i in range(num_comparisons):
    bfgs_dir = hist_bfgs['w'][i+1] - hist_bfgs['w'][i]
    newton_dir = hist_newton['direction'][i]
    
    # Normalize to avoid division by zero
    norm_bfgs = np.linalg.norm(bfgs_dir)
    norm_newton = np.linalg.norm(newton_dir)
    
    if norm_bfgs > 1e-12 and norm_newton > 1e-12:
        cos_sim = np.dot(bfgs_dir, newton_dir) / (norm_bfgs * norm_newton)
        cos_sim = np.clip(cos_sim, -1.0, 1.0)
    else:
        cos_sim = 0.0
    
    print(f"   {i+1:2d}       [{bfgs_dir[0]:6.3f}, {bfgs_dir[1]:6.3f}]    "
          f"[{newton_dir[0]:6.3f}, {newton_dir[1]:6.3f}]    {cos_sim:.6f}")

# 4. Hessian regularization analysis (for collinear case)
print("\n4. Hessian regularization analysis (ε=0.001):")
X_col = X.copy()
np.random.seed(42)  # For reproducibility of this specific analysis
X_col[:, 1] = X[:, 0] + 0.001 * np.random.randn(n)
w_test = np.array([0.5, -0.5])

H_no_reg = hess(w_test, X_col, y)
H_reg = hess(w_test, X_col, y) + 0.01 * np.eye(2)

eigvals_no_reg = eigvalsh(H_no_reg)
eigvals_reg = eigvalsh(H_reg)

# Filter out numerical noise
eigvals_no_reg_clean = eigvals_no_reg[eigvals_no_reg > 1e-12]
eigvals_reg_clean = eigvals_reg[eigvals_reg > 1e-12]

if len(eigvals_no_reg_clean) > 0:
    lambda_min_no_reg = np.min(eigvals_no_reg_clean)
else:
    lambda_min_no_reg = 0.0
    
if len(eigvals_reg_clean) > 0:
    lambda_min_reg = np.min(eigvals_reg_clean)
else:
    lambda_min_reg = 0.0

print(f"   Without regularization: λ_min = {lambda_min_no_reg:.2e}")
print(f"   With λ=0.01: λ_min = {lambda_min_reg:.2e}")
if lambda_min_no_reg > 1e-12:
    print(f"   Improvement factor: {lambda_min_reg/lambda_min_no_reg:.2e}")
else:
    print(f"   Improvement factor: ∞ (from near-zero to positive)")

# 5. Method anomalies
print("\n5. Method-specific anomalies:")

# GD: Find region of slow progress
if len(hist_gd['obj']) > 1000:
    gd_obj_diff = np.diff(hist_gd['obj'][:1000])
    slow_indices = np.where(np.abs(gd_obj_diff) < 1e-5)[0]
    if len(slow_indices) > 0:
        print(f"   GD: Slow progress at iterations {slow_indices[:5]}...")
        print(f"        Gradient norms: {hist_gd['norm_g'][slow_indices[0]]:.2e}")
else:
    print("   GD: Not enough iterations for anomaly detection")

# Newton: Check for backtracking
newton_small_steps = [i for i, s in enumerate(hist_newton['step']) if s < 0.1]
if newton_small_steps:
    print(f"   Newton: Backtracking at iterations {newton_small_steps}")

# BFGS: Check for non-monotonicity
bfgs_obj = hist_bfgs['obj']
non_monotonic = []
for i in range(1, len(bfgs_obj)-1):
    if bfgs_obj[i] > bfgs_obj[i-1] and bfgs_obj[i] > bfgs_obj[i+1]:
        non_monotonic.append(i)

if non_monotonic:
    print(f"   BFGS: Non-monotonic at iteration {non_monotonic[0]}")
else:
    print(f"   BFGS: No non-monotonic behavior detected")

# ====================
# 7. SUMMARY TABLE
# ====================

print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print("Method           Iterations  Final Objective  Gradient Norm  w estimate")
print("-" * 70)
print(f"Gradient Descent  {len(hist_gd['obj']):6d}       {hist_gd['obj'][-1]:12.6f}    {hist_gd['norm_g'][-1]:10.2e}  [{w_gd[0]:.4f}, {w_gd[1]:.4f}]")
print(f"Newton's Method   {len(hist_newton['obj']):6d}       {hist_newton['obj'][-1]:12.6f}    {hist_newton['norm_g'][-1]:10.2e}  [{w_newton[0]:.4f}, {w_newton[1]:.4f}]")
print(f"BFGS              {len(hist_bfgs['obj']):6d}       {hist_bfgs['obj'][-1]:12.6f}    {hist_bfgs['norm_g'][-1]:10.2e}  [{w_bfgs[0]:.4f}, {w_bfgs[1]:.4f}]")
print(f"True model        -              -             -             [{true_w[0]:.4f}, {true_w[1]:.4f}]")

print("\n" + "=" * 60)
print("COLLINEAR DATA SUMMARY")
print("=" * 60)
print("ε        Cond Number    Newton Iters  GD Iters   Acc (GD)  Acc (Newton)")
print("-" * 70)
for res in results:
    cond_str = f"{res['condition_number']:.2e}" if res['condition_number'] < np.inf else "∞"
    print(f"{res['epsilon']:.0e}    {cond_str:>10}    {res['newton_iterations']:8d}      {res['gd_iterations']:8d}    {res['accuracy_gd']:.4f}      {res['accuracy_newton']:.4f}")

print("\nAnalysis complete! All plots have been saved as PNG files.")
print("Generated files:")
print("- data_plot.png")
print("- decision_boundaries.png")
print("- convergence_plots.png")
print("- collinear_convergence.png")
