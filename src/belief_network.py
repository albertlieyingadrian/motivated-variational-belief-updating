import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict

@dataclass
class Belief:
    """
    Represents a belief node in the network.
    name: Name of the belief
    states: Possible states for this belief
    cpt: Conditional Probability Table - P(belief | parents)
    """
    name: str
    states: List[str]
    cpt: Dict[Tuple, np.ndarray]  # Maps parent state combinations to probability distributions
    current_state: Optional[str] = None

class BayesianNetwork:
    def __init__(self):
        self.beliefs: Dict[str, Belief] = {}
        self.graph = nx.DiGraph()  # Using DiGraph to ensure directed structure
        
    def add_belief(self, name: str, states: List[str]) -> None:
        """Add a new belief node to the network."""
        if name in self.beliefs:
            raise ValueError(f"Belief {name} already exists")
        
        # Initialize with empty CPT - will be set when parents are added
        belief = Belief(name=name, states=states, cpt={})
        self.beliefs[name] = belief
        self.graph.add_node(name)

    def add_edge(self, parent: str, child: str) -> None:
        """
        Add a directed edge from parent to child belief.
        Checks for cycles to maintain DAG property.
        """
        if parent not in self.beliefs or child not in self.beliefs:
            raise ValueError("Both beliefs must exist in network")
            
        # Temporarily add edge
        self.graph.add_edge(parent, child)
        
        # Check for cycles
        try:
            cycles = list(nx.find_cycle(self.graph))
            # If we get here, there are cycles
            self.graph.remove_edge(parent, child)
            raise ValueError(f"Adding edge {parent}->{child} would create cycle(s): {cycles}")
        except nx.NetworkXNoCycle:
            # No cycles found, edge is valid
            pass

    def set_cpt(self, belief_name: str, cpt: Dict[Tuple, np.ndarray]) -> None:
        """
        Set the Conditional Probability Table for a belief.
        
        Args:
            belief_name: Name of the belief
            cpt: Dictionary mapping parent state combinations to probability distributions
                 For beliefs without parents, use empty tuple as key
        """
        if belief_name not in self.beliefs:
            raise ValueError(f"Belief {belief_name} not found")
            
        belief = self.beliefs[belief_name]
        parents = list(self.graph.predecessors(belief_name))
        
        # Validate CPT structure
        for parent_states, probs in cpt.items():
            # Check parent states match network structure
            if len(parent_states) != len(parents):
                raise ValueError(f"CPT parent states don't match network structure for {belief_name}")
            
            # Check probability distribution
            if not np.allclose(np.sum(probs), 1.0):
                raise ValueError(f"Probabilities must sum to 1 for {belief_name}")
            
            if len(probs) != len(belief.states):
                raise ValueError(f"Probability distribution length must match number of states for {belief_name}")
        
        belief.cpt = cpt

    def get_belief_state(self, belief_name: str) -> str:
        """Get the current state of a belief."""
        return self.beliefs[belief_name].current_state

    def set_belief_state(self, belief_name: str, state: str) -> None:
        """Set the state of a belief and update descendants."""
        if belief_name not in self.beliefs:
            raise ValueError(f"Belief {belief_name} not found")
            
        belief = self.beliefs[belief_name]
        if state not in belief.states:
            raise ValueError(f"Invalid state {state} for belief {belief_name}")
            
        belief.current_state = state
        
        # Update descendants using belief propagation
        self._update_descendants(belief_name)

    def _update_descendants(self, belief_name: str) -> None:
        """Update all descendants of a belief using belief propagation."""
        descendants = nx.descendants(self.graph, belief_name)
        
        # Process nodes in topological order to ensure parents are processed before children
        for node in nx.topological_sort(self.graph):
            if node not in descendants:
                continue
                
            belief = self.beliefs[node]
            parents = list(self.graph.predecessors(node))
            
            # Get parent states
            parent_states = tuple(self.beliefs[p].current_state for p in parents)
            
            # Get probability distribution from CPT
            if parent_states in belief.cpt:
                probs = belief.cpt[parent_states]
                # Sample new state based on probability distribution
                belief.current_state = np.random.choice(belief.states, p=probs)

    def visualize_network(self, figsize=(12, 8)):
        """Create a visualization of the Bayesian network."""
        plt.figure(figsize=figsize)
        pos = nx.spring_layout(self.graph, k=1, iterations=50)
        
        # Draw the network with arrows
        nx.draw_networkx_edges(self.graph, pos, alpha=0.2,
                             edge_color='gray',
                             arrows=True,
                             arrowsize=20,
                             arrowstyle='->',
                             width=2)
        
        # Draw nodes with colors based on belief states
        node_colors = ['lightblue' if self.beliefs[node].current_state is None 
                      else 'lightgreen' for node in self.graph.nodes()]
        nx.draw_networkx_nodes(self.graph, pos, node_color=node_colors,
                             node_size=2000)
        
        # Add labels showing belief states
        labels = {node: f"{node}\n{self.beliefs[node].current_state or 'unset'}"
                 for node in self.graph.nodes()}
        nx.draw_networkx_labels(self.graph, pos, labels)
        
        plt.title('Bayesian Network State')
        plt.axis('off')
        plt.tight_layout()
        return plt.gcf()
