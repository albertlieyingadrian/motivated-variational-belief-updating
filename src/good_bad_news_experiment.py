"""
Good vs Bad News Experiment

This experiment studies how motivated reasoners react to good vs bad news by sweeping
through different evidence strengths and measuring final beliefs under different
parameter settings.

The agent starts with an initial belief and observes evidence parameterized as [x, 1-x].

We create two plots:
1. Effect of evidence weight α (for fixed λ)
2. Effect of conservatism λ (for fixed α)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from typing import List, Callable

from belief_update import evidence_weighted_update


def create_evidence_likelihood(evidence_strength: float, 
                             min_likelihood: float = 0.001,
                             max_likelihood: float = 0.999) -> np.ndarray:
    """Create evidence likelihood using single scalar parameterization.
    
    Args:
        evidence_strength: x value in [0,1] representing probability that evidence supports state 0
        min_likelihood: Minimum likelihood value to avoid log(0) (default 0.001)
        max_likelihood: Maximum likelihood value (default 0.99)
        
    Returns:
        Likelihood probabilities [p(e|s0), p(e|s1)]
    """
    # Clip evidence_strength to avoid numerical issues
    x_clipped = np.clip(evidence_strength, min_likelihood, max_likelihood)
    
    # Direct parameterization:
    # p(e|s0) = x (evidence supports state 0 with probability x)
    # p(e|s1) = 1-x (evidence supports state 1 with probability 1-x)
    p_e_given_s0 = x_clipped
    p_e_given_s1 = 1.0 - x_clipped
    
    return np.array([p_e_given_s0, p_e_given_s1])




def sweep_parameter_spectrum(initial_belief: np.ndarray,
                           utility_vector: np.ndarray,
                           evidence_strengths: np.ndarray,
                           param_values: np.ndarray,
                           param_type: str,
                           fixed_param_value: float) -> dict:
    """Sweep a parameter across a wide spectrum of values.
    
    Args:
        initial_belief: Initial belief distribution
        utility_vector: Linear utility coefficients
        evidence_strengths: Array of evidence strength values
        param_values: Array of parameter values to test
        param_type: Either 'alpha' or 'lambda'
        fixed_param_value: Value of the other parameter to keep fixed
        
    Returns:
        Dictionary mapping parameter values to arrays of final beliefs in state 0
    """
    results = {}
    
    for param_val in param_values:
        final_beliefs_state0 = []
        
        for x in evidence_strengths:
            likelihood = create_evidence_likelihood(x)
            
            if param_type == 'alpha':
                # Varying alpha, fixed lambda
                final_belief = evidence_weighted_update(
                    initial_belief, likelihood, utility_vector, fixed_param_value, param_val)
            else:  # param_type == 'lambda'
                # Varying lambda, fixed alpha
                final_belief = evidence_weighted_update(
                    initial_belief, likelihood, utility_vector, param_val, fixed_param_value)
            
            final_beliefs_state0.append(final_belief[0])
        
        results[param_val] = np.array(final_beliefs_state0)
    
    return results


def compute_bayes_posterior(initial_belief: np.ndarray, evidence_strengths: np.ndarray) -> np.ndarray:
    """Compute the Bayes posterior for each evidence strength.
    
    Args:
        initial_belief: Prior belief distribution
        evidence_strengths: Array of evidence strength values (x values)
        
    Returns:
        Array of posterior beliefs in state 0
    """
    bayes_posteriors = []
    
    for x in evidence_strengths:
        # Create likelihood without clipping for Bayes calculation
        # Use small epsilon to avoid exact 0/1 which could cause numerical issues
        epsilon = 1e-10
        x_safe = np.clip(x, epsilon, 1.0 - epsilon)
        likelihood = np.array([x_safe, 1.0 - x_safe])
        
        # Bayes rule: P(s|e) ∝ P(e|s) * P(s)
        unnormalized_posterior = likelihood * initial_belief
        posterior = unnormalized_posterior / np.sum(unnormalized_posterior)
        
        bayes_posteriors.append(posterior[0])  # Belief in state 0
    
    return np.array(bayes_posteriors)


def plot_parameter_envelope(evidence_strengths: np.ndarray,
                           parameter_values: np.ndarray,
                           parameter_name: str,
                           results: dict,
                           initial_belief: np.ndarray,
                           utility_vector: np.ndarray,
                           fixed_param_name: str,
                           fixed_param_value: float,
                           save_path: str):
    """Plot parameter envelope with colored spectrum showing all behaviors.
    
    Args:
        evidence_strengths: Array of evidence strength values (x-axis)
        parameter_values: Array of parameter values
        parameter_name: Name of the parameter being varied ('α' or 'λ')
        results: Dictionary mapping parameter values to belief arrays
        initial_belief: Initial belief distribution
        utility_vector: Utility preferences
        fixed_param_name: Name of the fixed parameter
        fixed_param_value: Value of the fixed parameter
        save_path: Where to save the plot
    """
    plt.figure(figsize=(14, 8))
    
    # Choose colormap
    if parameter_name == 'α':
        cmap = plt.cm.viridis  # Alpha (evidence sensitivity)
    else:
        cmap = plt.cm.plasma   # Lambda (belief conservatism)
    
    # Normalize parameter values for color mapping
    norm = plt.Normalize(vmin=parameter_values[0], vmax=parameter_values[-1])
    
    # Plot all curves colored by parameter value
    for param_val in parameter_values:
        color = cmap(norm(param_val))
        plt.plot(evidence_strengths, results[param_val], '-', 
                 linewidth=1.5, color=color, alpha=0.8)
    
    # Highlight boundary curves with thicker lines
    min_param = parameter_values[0]
    max_param = parameter_values[-1]
    
    plt.plot(evidence_strengths, results[min_param], '-', 
             linewidth=3, color=cmap(norm(min_param)), 
             label=f'{parameter_name} = {min_param} (minimum)')
    
    plt.plot(evidence_strengths, results[max_param], '-', 
             linewidth=3, color=cmap(norm(max_param)), 
             label=f'{parameter_name} = {max_param} (maximum)')
    
    # Add reference line for initial belief
    plt.axhline(y=initial_belief[0], color='gray', linestyle=':', linewidth=2, 
                label=f'Initial belief in State 0 ({initial_belief[0]:.1%})')
    
    # Compute and plot Bayes posterior with red styling
    bayes_posterior = compute_bayes_posterior(initial_belief, evidence_strengths)
    plt.plot(evidence_strengths, bayes_posterior, linewidth=2.5, color='red', linestyle='--', alpha=0.8,
             label='Bayesian Updating')
    
    # Create colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca(), pad=0.02, aspect=30)
    cbar.set_label(f'{parameter_name} value', fontsize=20)
    cbar.ax.tick_params(labelsize=16)
    
    plt.xlabel('Evidence Strength p(o|s=0)', fontsize=20)
    plt.ylabel('Final Belief in State 0', fontsize=20)
    # plt.title(f'Responses to  Colored by Parameter Value\n'
            #   f'{fixed_param_name} = {fixed_param_value}, Utility = {utility_vector}', fontsize=32)
    plt.legend(fontsize=14, loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tick_params(axis='both', which='major', labelsize=18)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {parameter_name} colored spectrum plot to {save_path}")


def run_good_bad_news_experiment():
    """Run the complete good vs bad news experiment."""
    
    print("Running Good vs Bad News Experiment...")
    print("="*50)
    
    # Experimental setup
    initial_belief = np.array([0.3, 0.7])  # Initially believes state 1 more likely
    utility_vector = np.array([0.0, 1.0])  # Agent prefers believing state 1 (good news when evidence supports state 1)
    
    # Evidence strength sweep (x values)
    evidence_strengths = np.linspace(0, 1, 51)  # 51 points from 0 to 1 for smoother plots
    
    print(f"Initial belief: {initial_belief} (30% belief in state 0, 70% in state 1)")
    print(f"Utility vector: {utility_vector} (strongly prefers state 1)")
    print(f"Evidence range: x ∈ [0, 1] with {len(evidence_strengths)} points")
    print(f"x = 0: Evidence favors State 1 (good news)")
    print(f"x = 1: Evidence favors State 0 (bad news)")
    print()
    
    # Create utility function for interface consistency (not actually used)
    utility_func = lambda b: np.dot(b, utility_vector)
    
    
    # Experiment 1: alpha envelope from 0 to 100
    print("Experiment 1: alpha Envelope (1 to 10)")
    alpha_spectrum = np.logspace(0, 1, 500)  # 1 to 10 with 500 points
    fixed_lambda_spectrum = 1.0
    
    alpha_spectrum_results = sweep_parameter_spectrum(
        initial_belief, utility_vector, evidence_strengths,
        alpha_spectrum, 'alpha', fixed_lambda_spectrum)
    
    plot_parameter_envelope(
        evidence_strengths, alpha_spectrum, 'α', alpha_spectrum_results,
        initial_belief, utility_vector, 'λ', fixed_lambda_spectrum,
        'figures/alpha_envelope_0_to_100.png')
    
    # Experiment 2: Lambda envelope from 1 to 10
    print("Experiment 2: Lambda Envelope (1 to 10)")
    lambda_spectrum = np.logspace(0, 1, 500)  # 1 to 10 with 500 points
    fixed_alpha_spectrum = 2.0
    
    lambda_spectrum_results = sweep_parameter_spectrum(
        initial_belief, utility_vector, evidence_strengths,
        lambda_spectrum, 'lambda', fixed_alpha_spectrum)
    
    plot_parameter_envelope(
        evidence_strengths, lambda_spectrum, 'λ', lambda_spectrum_results,
        initial_belief, utility_vector, 'α', fixed_alpha_spectrum,
        'figures/lambda_envelope_0_to_100.png')

    print("Generated plots:")
    print("- figures/alpha_envelope_0_to_100.png: alpha spectrum envelope (1-10)")
    print("- figures/lambda_envelope_0_to_100.png: Lambda spectrum envelope (1-10)")
    
    return alpha_spectrum_results, lambda_spectrum_results


if __name__ == "__main__":
    # Ensure figures directory exists
    os.makedirs('figures', exist_ok=True)
    
    
    # Run the main experiment
    alpha_spectrum_results, lambda_spectrum_results = run_good_bad_news_experiment() 