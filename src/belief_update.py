"""
Core belief updating function for motivated reasoning experiments.
"""

import numpy as np
from scipy.stats import entropy
from typing import Callable


def evidence_weighted_update(initial_belief: np.ndarray,
                            likelihood_probs: np.ndarray,
                            utility_vector: np.ndarray,
                            lambda_param: float,
                            evidence_weight: float = 1.0) -> np.ndarray:
    """
    Evidence-weighted motivated reasoning update.

    Optimizes: F(b) = U(b) + γ * E_b[log p(e|s)] - λ * KL(b || b_initial)

    Args:
        initial_belief: Initial belief state
        likelihood_probs: Evidence likelihood
        utility_vector: Linear utility coefficients
        lambda_param: Conservatism parameter (higher = more conservative)
        evidence_weight: Evidence sensitivity parameter (0 = ignore evidence, large = follow evidence)

    Returns:
        Final belief after motivated belief update
    """
    if lambda_param == 0:
        # Pure utility + evidence maximization, no conservatism
        combined_score = utility_vector + evidence_weight * np.log(np.clip(likelihood_probs, 1e-12, 1.0))
        optimal_belief = np.zeros_like(initial_belief)
        optimal_belief[np.argmax(combined_score)] = 1.0
        return optimal_belief

    # General case: softmax solution WITH evidence weighting
    eps = 1e-12
    safe_likelihood = np.clip(likelihood_probs, eps, 1.0)
    safe_initial = np.clip(initial_belief, eps, 1.0)

    # Combined "value" of each state considering utility and evidence
    combined_value = utility_vector + evidence_weight * np.log(safe_likelihood)

    # Optimal belief: b*_i ∝ b_initial_i * exp(combined_value_i / λ)
    log_weights = np.log(safe_initial) + combined_value / lambda_param

    # Numerical stability: subtract max before exponentiating
    max_log_weight = np.max(log_weights)
    weights = np.exp(log_weights - max_log_weight)

    return weights / np.sum(weights)



def compute_evidence_weighted_objective(belief_probs: np.ndarray,
                                      initial_probs: np.ndarray,
                                      utility_func: Callable,
                                      likelihood_probs: np.ndarray,
                                      lambda_param: float,
                                      evidence_weight: float = 1.0) -> float:
    """
    Compute the evidence-weighted motivated reasoning objective.

    F(b) = U(b) + γ * E_b[log p(evidence|state)] - λ * KL(b || b_initial)

    This allows for a spectrum from pure motivated reasoning (γ=0) to Bayesian-like (γ large).

    Args:
        belief_probs: Current belief probabilities
        initial_probs: Initial/original belief probabilities
        utility_func: Utility function U(b)
        likelihood_probs: Evidence likelihood p(evidence | state)
        lambda_param: Conservatism parameter (penalty for changing from initial beliefs)
        evidence_weight: Evidence sensitivity parameter γ (0 = ignore evidence, large = follow evidence)

    Returns:
        Evidence-weighted objective value
    """
    # Utility term
    utility = utility_func(belief_probs)

    # Evidence fit term: γ * E_b[log p(evidence | state)]
    eps = 1e-12
    safe_likelihood = np.clip(likelihood_probs, eps, 1.0)
    evidence_fit = evidence_weight * np.sum(belief_probs * np.log(safe_likelihood))

    # Conservatism term: -λ * KL(b || b_initial)
    kl_penalty = lambda_param * entropy(belief_probs, initial_probs)

    return utility + evidence_fit - kl_penalty

