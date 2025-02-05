import numpy as np
import pytest
from src.distributions import CategoricalDistribution, GaussianDistribution, MultivariateGaussianDistribution
from src.kl_divergence import compute_kl_divergence

def test_categorical_distribution():
    # Test categorical distribution
    p = CategoricalDistribution([0.3, 0.7])
    
    # Test probabilities
    assert np.isclose(p.prob(0), 0.3)
    assert np.isclose(p.prob(1), 0.7)
    
    # Test invalid probabilities
    with pytest.raises(ValueError):
        CategoricalDistribution([0.3, 0.8])  # Doesn't sum to 1
    with pytest.raises(ValueError):
        CategoricalDistribution([-0.1, 1.1])  # Negative probability

def test_gaussian_distribution():
    # Test univariate Gaussian
    g = GaussianDistribution(mean=0, std=1)
    
    # Test probability density
    assert np.isclose(g.prob(0), 1/np.sqrt(2*np.pi))
    
    # Test sampling
    samples = g.sample(1000)
    assert abs(np.mean(samples)) < 0.1  # Should be close to 0
    assert abs(np.std(samples) - 1) < 0.1  # Should be close to 1
    
    # Test invalid parameters
    with pytest.raises(ValueError):
        GaussianDistribution(mean=0, std=-1)

def test_multivariate_gaussian():
    mean = np.array([1, 2])
    cov = np.array([[2, 0.5], [0.5, 1]])
    
    g = MultivariateGaussianDistribution(mean, cov)
    
    # Test probability density
    x = np.array([1, 2])
    assert g.prob(x) > 0
    
    # Test sampling
    samples = g.sample(1000)
    assert samples.shape == (1000, 2)
    assert np.allclose(np.mean(samples, axis=0), mean, atol=0.1)
    
    # Test marginal distribution
    marginal = g.marginal([0])
    assert isinstance(marginal, MultivariateGaussianDistribution)
    assert marginal.dim == 1
    assert marginal.mean == mean[0]
    
    # Test invalid parameters
    with pytest.raises(ValueError):
        MultivariateGaussianDistribution(mean, np.array([[1, 0.5], [0.5, -1]]))  # Not positive definite

def test_gaussian_kl_divergence():
    # Test KL divergence between univariate Gaussians
    g1 = GaussianDistribution(0, 1)
    g2 = GaussianDistribution(1, 2)
    
    kl = compute_kl_divergence(g1, g2)
    assert kl >= 0  # KL divergence should be non-negative
    
    # Test KL divergence between multivariate Gaussians
    mean1 = np.array([0, 0])
    mean2 = np.array([1, 1])
    cov1 = np.array([[1, 0], [0, 1]])
    cov2 = np.array([[2, 0.5], [0.5, 2]])
    
    mg1 = MultivariateGaussianDistribution(mean1, cov1)
    mg2 = MultivariateGaussianDistribution(mean2, cov2)
    
    kl = compute_kl_divergence(mg1, mg2)
    assert kl >= 0  # KL divergence should be non-negative 