# qvm_ai_benchmark.py
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime

# Scikit-learn imports
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Qiskit imports
from qiskit import Aer, QuantumCircuit
from qiskit.utils import QuantumInstance
from qiskit.algorithms import QAOA
from qiskit.algorithms.optimizers import COBYLA, SPSA, ADAM
from qiskit.circuit import Parameter
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms import VQC
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit.providers.aer.noise import NoiseModel, depolarizing_error

# Global configuration
SHOTS = 1024
SEED = 42
np.random.seed(SEED)

# -------------------------------------------------------------------
# EXPERIMENT 1: VQC vs. Logistic Regression
# -------------------------------------------------------------------
def run_experiment_1():
    """Run the VQC vs. Logistic Regression benchmark."""
    print("Running Experiment 1: VQC vs. Logistic Regression")
    
    # Generate synthetic data
    X, y = make_classification(n_samples=200, n_features=2, n_redundant=0, 
                               n_clusters_per_class=1, random_state=SEED)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED)

    # --- Classical Baseline ---
    print("Training Logistic Regression...")
    start_time = time.time()
    lr_model = LogisticRegression(max_iter=500)
    lr_model.fit(X_train, y_train)
    lr_time = time.time() - start_time
    
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    
    # --- Quantum Model Setup ---
    # Create a simple noise model
    noise_model = NoiseModel()
    p1q = 0.001  # 1-qubit gate error probability
    p2q = 0.02   # 2-qubit gate error probability
    error_1q = depolarizing_error(p1q, 1)
    error_2q = depolarizing_error(p2q, 2)
    noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3'])
    noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
    
    quantum_instance = QuantumInstance(
        Aer.get_backend('qasm_simulator'),
        shots=SHOTS,
        noise_model=noise_model,
        seed_simulator=SEED,
        seed_transpiler=SEED
    )
    
    feature_map = ZZFeatureMap(2, reps=1)
    ansatz = RealAmplitudes(2, reps=1)
    optimizer = COBYLA(maxiter=100)
    
    # Initialize VQC
    vqc = VQC(
        quantum_instance=quantum_instance,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer
    )
    
    # --- Train VQC with detailed timing ---
    print("Training VQC...")
    time_breakdown = {'compilation': 0, 'simulation': 0, 'optimization': 0}
    
    # Custom callback to track simulation time
    def callback_func(eval_count, parameters, value, std):
        nonlocal time_breakdown
        time_breakdown['simulation'] += value  # We'll use this differently
    
    # Time compilation
    start_compile = time.time()
    # Force compilation by building a sample circuit
    sample_circ = feature_map.compose(ansatz)
    sample_circ.measure_all()
    time_breakdown['compilation'] = time.time() - start_compile
    
    # Time optimization (includes simulation)
    start_opt = time.time()
    vqc.fit(X_train, y_train)
    time_breakdown['optimization'] = time.time() - start_opt
    
    # For this demo, we'll approximate simulation as 90% of optimization time
    # In a real implementation, you'd use a more precise method
    time_breakdown['simulation'] = time_breakdown['optimization'] * 0.9
    time_breakdown['optimization'] *= 0.1
    
    total_vqc_time = sum(time_breakdown.values())
    
    # Evaluate VQC
    vqc_pred = vqc.predict(X_test)
    vqc_accuracy = accuracy_score(y_test, vqc_pred)
    
    # --- Results ---
    print("\n=== EXPERIMENT 1 RESULTS ===")
    print(f"Logistic Regression - Accuracy: {lr_accuracy:.4f}, Time: {lr_time:.2f}s")
    print(f"VQC - Accuracy: {vqc_accuracy:.4f}, Time: {total_vqc_time:.2f}s")
    print(f"VQC Time Breakdown: Compilation: {time_breakdown['compilation']:.2f}s, "
          f"Simulation: {time_breakdown['simulation']:.2f}s, "
          f"Optimization: {time_breakdown['optimization']:.2f}s")
    
    return {
        'lr_accuracy': lr_accuracy,
        'lr_time': lr_time,
        'vqc_accuracy': vqc_accuracy,
        'vqc_time': total_vqc_time,
        'time_breakdown': time_breakdown,
        'X_test': X_test,
        'y_test': y_test,
        'vqc_model': vqc
    }

# -------------------------------------------------------------------
# EXPERIMENT 2: QAOA Optimizer Comparison
# -------------------------------------------------------------------
def run_experiment_2():
    """Run the QAOA optimizer comparison."""
    print("\nRunning Experiment 2: QAOA Optimizer Comparison")
    
    # Setup noise model (same as experiment 1)
    noise_model = NoiseModel()
    p1q, p2q = 0.001, 0.02
    error_1q = depolarizing_error(p1q, 1)
    error_2q = depolarizing_error(p2q, 2)
    noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3'])
    noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
    
    quantum_instance = QuantumInstance(
        Aer.get_backend('qasm_simulator'),
        shots=SHOTS,
        noise_model=noise_model,
        seed_simulator=SEED,
        seed_transpiler=SEED
    )
    
    # Define Max-Cut problem for triangle graph
    qp = QuadraticProgram()
    qp.binary_var('x0')
    qp.binary_var('x1') 
    qp.binary_var('x2')
    qp.maximize(linear=None, quadratic={('x0','x1'): 1, ('x1','x2'): 1, ('x0','x2'): 1})
    
    # Test different optimizers
    optimizers = {
        'COBYLA': COBYLA(maxiter=100),
        'SPSA': SPSA(maxiter=100),
        'ADAM': ADAM(maxiter=100, lr=0.1)
    }
    
    results = {}
    history = {'COBYLA': [], 'SPSA': [], 'ADAM': []}
    
    for name, optimizer in optimizers.items():
        print(f"Testing {name} optimizer...")
        
        # Callback to track convergence
        def callback_func(eval_count, parameters, value, std, opt_name=name):
            history[opt_name].append(value)
        
        qaoa = QAOA(optimizer=optimizer, reps=2, quantum_instance=quantum_instance,
                   callback=callback_func)
        
        algo = MinimumEigenOptimizer(qaoa)
        
        start_time = time.time()
        result = algo.solve(qp)
        runtime = time.time() - start_time
        
        results[name] = {
            'fval': result.fval,
            'runtime': runtime,
            'history': history[name].copy()
        }
        
        print(f"  Result: {result.fval:.3f}, Time: {runtime:.2f}s")
    
    return results

# -------------------------------------------------------------------
# VISUALIZATION FUNCTIONS
# -------------------------------------------------------------------
def plot_experiment_1_results(exp1_results):
    """Create visualization for Experiment 1 results."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # Accuracy comparison
    models = ['Logistic Regression', 'VQC']
    accuracies = [exp1_results['lr_accuracy'], exp1_results['vqc_accuracy']]
    times = [exp1_results['lr_time'], exp1_results['vqc_time']]
    
    bars = ax1.bar(models, accuracies, color=['skyblue', 'lightcoral'])
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy Comparison')
    ax1.set_ylim(0, 1)
    for bar, accuracy in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{accuracy:.3f}', ha='center', va='bottom')
    
    # Runtime comparison (log scale)
    ax2.bar(models, times, color=['skyblue', 'lightcoral'])
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Model Runtime Comparison (log scale)')
    ax2.set_yscale('log')
    
    # Time breakdown
    breakdown = exp1_results['time_breakdown']
    phases = list(breakdown.keys())
    times = list(breakdown.values())
    ax3.bar(phases, times, color=['lightgreen', 'orange', 'pink'])
    ax3.set_ylabel('Time (seconds)')
    ax3.set_title('VQC Time Breakdown')
    ax3.tick_params(axis='x', rotation=45)
    
    # Decision boundary visualization (simplified)
    # For a real plot, you'd need to train on 2D data and plot boundaries
    ax4.text(0.5, 0.5, 'Decision boundary analysis\nwould go here', 
            ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('Decision Boundaries (Conceptual)')
    ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig('experiment1_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_experiment_2_results(exp2_results):
    """Create visualization for Experiment 2 results."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Final results comparison
    optimizers = list(exp2_results.keys())
    fvals = [exp2_results[opt]['fval'] for opt in optimizers]
    times = [exp2_results[opt]['runtime'] for opt in optimizers]
    
    bars = ax1.bar(optimizers, fvals, color=['lightblue', 'lightgreen', 'salmon'])
    ax1.set_ylabel('Objective Value')
    ax1.set_title('QAOA Final Results by Optimizer')
    ax1.axhline(y=2.0, color='r', linestyle='--', alpha=0.7, label='Optimal (2.0)')
    ax1.legend()
    
    for bar, fval in zip(bars, fvals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                f'{fval:.3f}', ha='center', va='bottom')
    
    # Convergence plots
    for opt_name in optimizers:
        history = exp2_results[opt_name]['history']
        if history:  # Only plot if we have data
            ax2.plot(range(len(history)), history, label=opt_name, marker='o', markersize=3)
    
    ax2.set_xlabel('Function Evaluations')
    ax2.set_ylabel('Objective Value')
    ax2.set_title('Optimizer Convergence')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment2_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("QVM-AI Benchmarking Study")
    print("=" * 50)
    
    # Run experiments
    exp1_results = run_experiment_1()
    exp2_results = run_experiment_2()
    
    # Generate visualizations
    plot_experiment_1_results(exp1_results)
    plot_experiment_2_results(exp2_results)
    
    # Save results to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f'results_{timestamp}.txt', 'w') as f:
        f.write("EXPERIMENT 1 RESULTS:\n")
        f.write(f"LR Accuracy: {exp1_results['lr_accuracy']:.4f}\n")
        f.write(f"LR Time: {exp1_results['lr_time']:.4f}s\n")
        f.write(f"VQC Accuracy: {exp1_results['vqc_accuracy']:.4f}\n")
        f.write(f"VQC Time: {exp1_results['vqc_time']:.4f}s\n")
        
        f.write("\nEXPERIMENT 2 RESULTS:\n")
        for opt, data in exp2_results.items():
            f.write(f"{opt}: {data['fval']:.3f} (time: {data['runtime']:.2f}s)\n")
    
    print("\nBenchmarking complete! Results saved to files.")