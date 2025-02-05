import numpy as np
from typing import List, Tuple, Dict, Union
import scipy.stats as stats

class Distribution:
    """Base class for probability distributions"""
    def __init__(self):
        pass

    def prob(self, x):
        """Return probability of x"""
        raise NotImplementedError

class CategoricalDistribution(Distribution):
    """
    Represents a categorical (discrete) probability distribution
    """
    def __init__(self, probabilities):
        probabilities = np.array(probabilities)  # Convert to numpy array
        
        # Validate probabilities
        for i in probabilities:
            if i < 0:
                raise ValueError("Probabilities cannot be negative")
        if not np.isclose(np.sum(probabilities), 1.0):
            raise ValueError("Probabilities must sum to 1")
            
        self.probabilities = probabilities

    def prob(self, x: int) -> float:
        """Return probability of outcome x"""
        return self.probabilities[x]

    def __len__(self):
        return len(self.probabilities)

class GaussianDistribution(Distribution):
    """
    Represents a univariate Gaussian (normal) distribution
    """
    def __init__(self, mean: float, std: float):
        """
        Initialize Gaussian distribution
        
        Args:
            mean: Mean (μ) of the distribution
            std: Standard deviation (σ) of the distribution
        """
        if std <= 0:
            raise ValueError("Standard deviation must be positive")
            
        self.mean = mean
        self.std = std
        self._dist = stats.norm(mean, std)
        
    def prob(self, x: float) -> float:
        """Return probability density at x"""
        return self._dist.pdf(x)
    
    def sample(self, size: int = 1) -> Union[float, np.ndarray]:
        """Generate random samples from the distribution"""
        return self._dist.rvs(size=size)
    
    def cdf(self, x: float) -> float:
        """Return cumulative distribution function at x"""
        return self._dist.cdf(x)

class MultivariateGaussianDistribution(Distribution):
    """
    Represents a multivariate Gaussian distribution
    """
    def __init__(self, mean: np.ndarray, covariance: np.ndarray):
        """
        Initialize multivariate Gaussian distribution
        
        Args:
            mean: Mean vector (μ) of the distribution
            covariance: Covariance matrix (Σ) of the distribution
        """
        mean = np.array(mean)
        covariance = np.array(covariance)
        
        # Validate inputs
        if mean.ndim != 1:
            raise ValueError("Mean must be a 1D vector")
        if covariance.ndim != 2:
            raise ValueError("Covariance must be a 2D matrix")
        if covariance.shape[0] != covariance.shape[1]:
            raise ValueError("Covariance matrix must be square")
        if mean.shape[0] != covariance.shape[0]:
            raise ValueError("Mean and covariance dimensions must match")
            
        # Check if covariance matrix is positive definite
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            raise ValueError("Covariance matrix must be positive definite")
            
        self.mean = mean
        self.covariance = covariance
        self.dim = mean.shape[0]
        self._dist = stats.multivariate_normal(mean, covariance)
        
    def prob(self, x: np.ndarray) -> float:
        """Return probability density at x"""
        return self._dist.pdf(x)
    
    def sample(self, size: int = 1) -> np.ndarray:
        """Generate random samples from the distribution"""
        return self._dist.rvs(size=size)
    
    def marginal(self, indices: List[int]) -> 'MultivariateGaussianDistribution':
        """
        Return marginal distribution for given dimensions
        
        Args:
            indices: List of indices to marginalize over
            
        Returns:
            Marginalized Gaussian distribution
        """
        marginal_mean = self.mean[indices]
        marginal_cov = self.covariance[np.ix_(indices, indices)]
        return MultivariateGaussianDistribution(marginal_mean, marginal_cov)