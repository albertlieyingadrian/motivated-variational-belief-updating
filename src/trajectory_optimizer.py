import numpy as np
from typing import List, Optional
from .distributions import Distribution, CategoricalDistribution, GaussianDistribution, MultivariateGaussianDistribution
from .kl_divergence import compute_kl_divergence

class BeliefTrajectoryOptimizer:
    """
    Optimizer for finding optimal belief trajectories between two distributions
    """
    def __init__(self, 
                 initial_dist: Distribution, 
                 target_dist: Distribution,
                 num_steps: int):
        """
        Initialize the optimizer
        
        Args:
            initial_dist: Starting distribution P_A
            target_dist: Target distribution P_B
            num_steps: Number of steps k in the trajectory
        """
        self.initial_dist = initial_dist
        self.target_dist = target_dist
        self.num_steps = num_steps
        
    def optimize(self, max_iterations: int = 1000, tolerance: float = 1e-6) -> List[Distribution]:
        """
        Find optimal trajectory between initial and target distributions
        
        Args:
            max_iterations: Maximum number of optimization iterations
            tolerance: Convergence tolerance
            
        Returns:
            List of distributions representing the optimal trajectory
        """
        # Initialize with linear interpolation
        trajectory = self._initialize_trajectory()
        
        prev_cost = float('inf')
        for iteration in range(max_iterations):
            # Optimize each intermediate distribution
            trajectory = self._optimize_step(trajectory)
            
            # Compute current cost
            current_cost = self._compute_trajectory_cost(trajectory)
            
            # Check convergence
            if abs(prev_cost - current_cost) < tolerance:
                break
                
            prev_cost = current_cost
            
        return trajectory
    
    def _initialize_trajectory(self):
        """Initialize trajectory with linear interpolation between distributions"""
        trajectory = [self.initial_dist]
        
        if isinstance(self.initial_dist, CategoricalDistribution):
            # Linear interpolation between probabilities
            for t in np.linspace(0, 1, self.num_steps)[1:]:
                p_init = self.initial_dist.probabilities
                p_target = self.target_dist.probabilities
                p_t = (1 - t) * p_init + t * p_target
                trajectory.append(CategoricalDistribution(p_t))
                
        elif isinstance(self.initial_dist, GaussianDistribution):
            # Linear interpolation for means, exponential for std
            for t in np.linspace(0, 1, self.num_steps)[1:]:
                mean_t = (1 - t) * self.initial_dist.mean + t * self.target_dist.mean
                log_std_t = (1 - t) * np.log(self.initial_dist.std) + t * np.log(self.target_dist.std)
                std_t = np.exp(log_std_t)
                trajectory.append(GaussianDistribution(mean=mean_t, std=std_t))
                
        elif isinstance(self.initial_dist, MultivariateGaussianDistribution):
            # Linear interpolation for means, geodesic for covariance
            sqrtΣ1 = np.linalg.cholesky(self.initial_dist.covariance)
            M = np.linalg.solve(sqrtΣ1, self.target_dist.covariance)
            M = np.linalg.solve(sqrtΣ1.T, M.T).T
            eigvals, eigvecs = np.linalg.eigh(M)
            
            for t in np.linspace(0, 1, self.num_steps)[1:]:
                mean_t = (1 - t) * self.initial_dist.mean + t * self.target_dist.mean
                D = np.diag(eigvals ** t)
                Σt = sqrtΣ1 @ eigvecs @ D @ eigvecs.T @ sqrtΣ1.T
                trajectory.append(MultivariateGaussianDistribution(mean=mean_t, covariance=Σt))
        
        else:
            raise NotImplementedError(f"Not implemented for {type(self.initial_dist)}")
        
        return trajectory
    
    def _optimize_step(self, trajectory: List[Distribution]) -> List[Distribution]:
        """Perform one optimization step"""
        # For now, using a simple gradient descent approach
        # This can be improved with more sophisticated optimization methods
        new_trajectory = [trajectory[0]]  # Keep initial distribution fixed
        
        for i in range(1, len(trajectory)-1):
            # Compute gradient for current distribution
            current_dist = trajectory[i]
            prev_dist = trajectory[i-1]
            next_dist = trajectory[i+1]
            
            # Simple gradient step (this is a placeholder - needs proper implementation)
            # In practice, we need to solve for the optimal intermediate distribution
            # using the Euler-Lagrange equations
            
            new_trajectory.append(current_dist)  # Placeholder
            
        new_trajectory.append(trajectory[-1])  # Keep target distribution fixed
        return new_trajectory
    
    def _compute_trajectory_cost(self, trajectory: List[Distribution]) -> float:
        """Compute total cost of trajectory"""
        total_cost = 0.0
        for i in range(len(trajectory)-1):
            total_cost += compute_kl_divergence(trajectory[i+1], trajectory[i])
        return total_cost 