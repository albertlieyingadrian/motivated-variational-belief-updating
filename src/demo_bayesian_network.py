from belief_network import BayesianNetwork
import numpy as np
import matplotlib.pyplot as plt

def create_student_network():
    """
    Creates a Bayesian network modeling student performance:
    - Difficulty (easy/hard)
    - Intelligence (high/low)
    - Grade (A/B/C)
    - Letter of Recommendation (strong/weak)
    """
    bn = BayesianNetwork()

    # Add nodes
    bn.add_belief("difficulty", ["easy", "hard"])
    bn.add_belief("intelligence", ["high", "low"])
    bn.add_belief("grade", ["A", "B", "C"])
    bn.add_belief("letter", ["strong", "weak"])

    # Add edges
    bn.add_edge("difficulty", "grade")
    bn.add_edge("intelligence", "grade")
    bn.add_edge("grade", "letter")
    bn.add_edge("intelligence", "letter")

    # Set CPTs
    # P(difficulty)
    bn.set_cpt("difficulty", {(): np.array([0.6, 0.4])})  # [P(easy), P(hard)]

    # P(intelligence)
    bn.set_cpt("intelligence", {(): np.array([0.7, 0.3])})  # [P(high), P(low)]

    # P(grade | difficulty, intelligence)
    bn.set_cpt("grade", {
        ("easy", "high"): np.array([0.8, 0.15, 0.05]),    # P(grade | easy, high)
        ("easy", "low"): np.array([0.3, 0.4, 0.3]),     # P(grade | easy, low)
        ("hard", "high"): np.array([0.5, 0.3, 0.2]),    # P(grade | hard, high)
        ("hard", "low"): np.array([0.1, 0.3, 0.6])      # P(grade | hard, low)
    })

    # P(letter | grade, intelligence)
    bn.set_cpt("letter", {
        ("A", "high"): np.array([0.9, 0.1]),
        ("A", "low"): np.array([0.7, 0.3]),
        ("B", "high"): np.array([0.8, 0.2]),
        ("B", "low"): np.array([0.5, 0.5]),
        ("C", "high"): np.array([0.4, 0.6]),
        ("C", "low"): np.array([0.2, 0.8])
    })

    return bn

def demonstrate_inference(bn):
    """Run different inference scenarios and show results."""
    
    # Scenario 1: No evidence
    plt.figure(figsize=(15, 5))
    
    plt.subplot(131)
    bn.visualize_network()
    plt.title("Initial Network\n(No Evidence)")
    
    # Scenario 2: Evidence of high intelligence
    bn.set_belief_state("intelligence", "high")
    plt.subplot(132)
    bn.visualize_network()
    plt.title("After Setting\nIntelligence = High")
    
    # Scenario 3: Additional evidence of grade A
    bn.set_belief_state("grade", "A")
    plt.subplot(133)
    bn.visualize_network()
    plt.title("After Setting\nGrade = A")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Create and demonstrate the network
    bn = create_student_network()
    demonstrate_inference(bn)
