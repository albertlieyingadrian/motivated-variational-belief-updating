import numpy as np
from typing import List
from .distributions import Distribution, CategoricalDistribution, GaussianDistribution, MultivariateGaussianDistribution

def compute_kl_divergence(p1: Distribution, p2: Distribution) -> float:
    """
    Compute KL divergence KL(P1||P2)
    
    Args:
        p1: First distribution (P1)
        p2: Second distribution (P2)
    
    Returns:
        KL divergence value
    """
    if isinstance(p1, CategoricalDistribution) and isinstance(p2, CategoricalDistribution):
        # For discrete distributions
        kl = 0.0
        for i in range(len(p1)):
            if p1.prob(i) > 0:  # Only consider non-zero probabilities
                kl += p1.prob(i) * np.log(p1.prob(i) / p2.prob(i))
        return kl
        
    elif isinstance(p1, GaussianDistribution) and isinstance(p2, GaussianDistribution):
        # For univariate Gaussian distributions
        # KL(P1||P2) = log(σ2/σ1) + (σ1^2 + (μ1-μ2)^2)/(2σ2^2) - 1/2
        var1, var2 = p1.std**2, p2.std**2
        return (np.log(p2.std/p1.std) + 
                (var1 + (p1.mean - p2.mean)**2)/(2*var2) - 0.5)
                
    elif isinstance(p1, MultivariateGaussianDistribution) and isinstance(p2, MultivariateGaussianDistribution):
        # For multivariate Gaussian distributions
        # KL(P1||P2) = 0.5 * [tr(Σ2^(-1)Σ1) + (μ2-μ1)^T Σ2^(-1) (μ2-μ1) - k + ln(|Σ2|/|Σ1|)]
        k = p1.dim
        diff = p2.mean - p1.mean
        
        # Compute terms
        term1 = np.trace(np.linalg.solve(p2.covariance, p1.covariance))
        term2 = diff.T @ np.linalg.solve(p2.covariance, diff)
        term3 = np.log(np.linalg.det(p2.covariance)/np.linalg.det(p1.covariance))
        
        return 0.5 * (term1 + term2 - k + term3)
        
    else:
        raise NotImplementedError(f"KL divergence not implemented for {type(p1)} and {type(p2)}") 