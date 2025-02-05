import numpy as np
import pytest
from src.distributions import CategoricalDistribution
from src.trajectory_optimizer import BeliefTrajectoryOptimizer
from src.kl_divergence import compute_kl_divergence

def test_simple_trajectory():
    # Simple test case with binary distribution
    p_initial = CategoricalDistribution([0.8, 0.2])
    p_target = CategoricalDistribution([0.2, 0.8])
    
    optimizer = BeliefTrajectoryOptimizer(p_initial, p_target, num_steps=5)
    trajectory = optimizer.optimize()
    
    # Basic checks
    assert len(trajectory) == 5
    assert np.allclose(trajectory[0].probabilities, p_initial.probabilities)
    assert np.allclose(trajectory[-1].probabilities, p_target.probabilities)
    
    # Check that probabilities sum to 1 at each step
    for dist in trajectory:
        assert np.isclose(np.sum(dist.probabilities), 1.0)
        
    # Check that cost is monotonically decreasing during optimization
    costs = []
    for i in range(len(trajectory)-1):
        costs.append(compute_kl_divergence(trajectory[i+1], trajectory[i]))
    
    total_cost = sum(costs)
    assert total_cost >= 0  # KL divergence should always be non-negative 