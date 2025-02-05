import numpy as np
import matplotlib.pyplot as plt
from distributions import GaussianDistribution
from kl_divergence import compute_kl_divergence

def plot_kl_divergence_field(reference_mean=0.0, reference_std=1.0, 
                           mean_range=(-3, 3), std_range=(0.1, 3),
                           resolution=100):
    """
    Plot KL divergence field for univariate Gaussian distributions.
    
    Args:
        reference_mean: Mean of reference distribution
        reference_std: Standard deviation of reference distribution
        mean_range: (min, max) range for mean parameter
        std_range: (min, max) range for standard deviation parameter
        resolution: Number of points along each axis
    """
    # Create reference distribution
    reference_dist = GaussianDistribution(mean=reference_mean, std=reference_std)
    
    # Create parameter grids
    means = np.linspace(mean_range[0], mean_range[1], resolution)
    stds = np.linspace(std_range[0], std_range[1], resolution)
    mean_grid, std_grid = np.meshgrid(means, stds)
    
    # Compute KL divergence for each point
    kl_field = np.zeros_like(mean_grid)
    for i in range(resolution):
        for j in range(resolution):
            target_dist = GaussianDistribution(mean=mean_grid[i,j], std=std_grid[i,j])
            kl_field[i,j] = compute_kl_divergence(reference_dist, target_dist)
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Plot heatmap
    plt.pcolormesh(mean_grid, std_grid, kl_field, shading='auto', cmap='viridis')
    plt.colorbar(label='KL Divergence')
    
    # Mark reference distribution
    plt.plot(reference_mean, reference_std, 'r*', markersize=15, label='Reference')
    
    # Add contour lines
    contour_levels = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    contours = plt.contour(mean_grid, std_grid, kl_field, levels=contour_levels, colors='white', alpha=0.5)
    plt.clabel(contours, inline=True, fontsize=8)
    
    # Customize plot
    plt.xlabel('Mean (μ)')
    plt.ylabel('Standard Deviation (σ)')
    plt.title('KL Divergence Field from Reference Gaussian')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    return plt

def main():
    # Example usage
    plot_kl_divergence_field(
        reference_mean=0.0,
        reference_std=1.0,
        mean_range=(-3, 3),
        std_range=(0.1, 3),
        resolution=100
    )
    plt.show()

if __name__ == "__main__":
    main()