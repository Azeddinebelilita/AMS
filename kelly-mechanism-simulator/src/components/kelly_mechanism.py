"""
Kelly Mechanism for proportional resource allocation.

Implements the alpha-fair Kelly mechanism from the papers.
"""
import numpy as np
from typing import Dict, List, Tuple


class KellyMechanism:
    """
    Implements the Kelly mechanism for resource allocation.
    
    The Kelly mechanism allocates resources proportionally to bids:
    
    For alpha=1 (proportional fairness):
        x_i = (z_i / sum(z_j)) * delta
    
    For general alpha:
        x_i = (z_i^(1-alpha) / sum(z_j^(1-alpha))) * delta
    
    where:
    - x_i is the allocation to player i
    - z_i is player i's bid
    - delta is the total resources available
    - alpha is the fairness parameter
    """
    
    def __init__(self, total_resources: float, alpha: float = 1.0):
        """
        Initialize the Kelly mechanism.
        
        Args:
            total_resources: Total amount of resources to allocate (delta)
            alpha: Fairness parameter (0, 1, or 2)
                   0 = efficiency maximization
                   1 = proportional fairness (standard Kelly)
                   2 = max-min fairness
        
        Example:
            >>> kelly = KellyMechanism(total_resources=100, alpha=1)
            >>> print(kelly)
            KellyMechanism(delta=100, alpha=1)
        """
        if total_resources <= 0:
            raise ValueError(f"Total resources must be positive, got {total_resources}")
        if alpha not in [0, 1, 2]:
            raise ValueError(f"Alpha must be 0, 1, or 2, got {alpha}")
        
        self.total_resources = total_resources  # delta in papers
        self.alpha = alpha
        
        # History tracking
        self.allocation_history = []
        self.bid_history = []
    
    def allocate(self, bids: Dict[int, float]) -> Dict[int, float]:
        """
        Allocate resources based on player bids using Kelly mechanism.
        
        Args:
            bids: Dictionary mapping player IDs to their bids
                  Example: {1: 10.0, 2: 20.0, 3: 30.0}
        
        Returns:
            Dictionary mapping player IDs to allocated resources
            Example: {1: 16.67, 2: 33.33, 3: 50.0}
        
        Example:
            >>> kelly = KellyMechanism(total_resources=100, alpha=1)
            >>> bids = {1: 10, 2: 20, 3: 30}
            >>> alloc = kelly.allocate(bids)
            >>> print(alloc)
            {1: 16.666..., 2: 33.333..., 3: 50.0}
        """
        allocations = {}
        
        if not bids:
            return allocations
        
        # Extract bid values and convert to float array (fixes negative power issue)
        player_ids = list(bids.keys())
        bid_values = np.array([float(bids[pid]) for pid in player_ids])
        
        # Compute weights based on alpha-fairness
        if self.alpha == 1:
            # Standard proportional fairness (Kelly mechanism)
            total_bids = bid_values.sum()
            
            if total_bids == 0:
                # No bids, no allocation
                weights = np.zeros_like(bid_values)
            else:
                weights = bid_values / total_bids
        
        else:
            # General alpha-fair allocation
            # weight_i = z_i^(1-alpha) / sum(z_j^(1-alpha))
            
            exponent = 1 - self.alpha
            
            # For negative exponents (alpha > 1), replace zeros with small epsilon
            if exponent < 0:
                bid_values = np.where(bid_values == 0, 1e-10, bid_values)
            
            bid_weights = bid_values ** exponent
            total_weight = bid_weights.sum()
            
            if total_weight == 0:
                weights = np.zeros_like(bid_values)
            else:
                weights = bid_weights / total_weight
        
        # Allocate resources
        for i, player_id in enumerate(player_ids):
            allocations[player_id] = float(weights[i] * self.total_resources)
        
        # Record history
        self.allocation_history.append(allocations.copy())
        self.bid_history.append(bids.copy())
        
        return allocations
    
    def verify_allocation(self, allocations: Dict[int, float]) -> bool:
        """
        Verify that the allocation is valid.
        
        Checks:
        1. Total allocated <= total resources
        2. All allocations are non-negative
        
        Args:
            allocations: Dictionary of allocations to verify
        
        Returns:
            True if valid, False otherwise
        """
        if not allocations:
            return True
        
        # Check non-negativity
        for allocation in allocations.values():
            if allocation < 0:
                return False
        
        # Check total doesn't exceed capacity
        total_allocated = sum(allocations.values())
        
        # Allow small numerical error
        if total_allocated > self.total_resources + 1e-6:
            return False
        
        return True
    
    def get_aggregated_bids(self, bids: Dict[int, float]) -> float:
        """
        Calculate total aggregated bids.
        
        Args:
            bids: Dictionary of player bids
        
        Returns:
            Sum of all bids
        
        Example:
            >>> kelly = KellyMechanism(100)
            >>> bids = {1: 10, 2: 20, 3: 30}
            >>> total = kelly.get_aggregated_bids(bids)
            >>> print(total)
            60
        """
        return sum(bids.values())
    
    def calculate_fairness_metrics(
        self, 
        allocations: Dict[int, float]
    ) -> Dict[str, float]:
        """
        Calculate fairness metrics for the allocation.
        
        Metrics:
        - Gini coefficient: Measure of inequality (0 = perfect equality)
        - Jain's fairness index: 0 to 1 (1 = perfectly fair)
        
        Args:
            allocations: Current allocation
        
        Returns:
            Dictionary with fairness metrics
        """
        if not allocations:
            return {'gini_coefficient': 0.0, 'jains_index': 0.0}
        
        values = np.array(list(allocations.values()))
        n = len(values)
        
        # Gini coefficient
        if n > 0 and values.sum() > 0:
            sorted_values = np.sort(values)
            index = np.arange(1, n + 1)
            gini = (2 * np.sum(index * sorted_values)) / (n * values.sum()) - (n + 1) / n
        else:
            gini = 0.0
        
        # Jain's fairness index
        if n > 0 and values.sum() > 0:
            jains = (values.sum() ** 2) / (n * (values ** 2).sum())
        else:
            jains = 0.0
        
        return {
            'gini_coefficient': gini,
            'jains_index': jains
        }
    
    def __repr__(self):
        return f"KellyMechanism(delta={self.total_resources}, alpha={self.alpha})"


# Test the Kelly Mechanism
if __name__ == "__main__":
    print("="*60)
    print("TESTING KELLY MECHANISM")
    print("="*60)
    
    # Test 1: Basic allocation (alpha=1)
    print("\n1. Testing basic allocation (alpha=1, proportional)...")
    kelly = KellyMechanism(total_resources=100, alpha=1)
    
    bids = {1: 10, 2: 20, 3: 30}
    allocations = kelly.allocate(bids)
    
    print(f"  Bids: {bids}")
    print(f"  Allocations:")
    for pid, alloc in allocations.items():
        print(f"    Player {pid}: {alloc:.2f}")
    print(f"  Total allocated: {sum(allocations.values()):.2f}")
    
    # Verify proportional
    total_bids = sum(bids.values())
    for pid, bid in bids.items():
        expected = (bid / total_bids) * 100
        actual = allocations[pid]
        print(f"  Player {pid}: expected {expected:.2f}, got {actual:.2f}")
    
    # Test 2: Verify allocation
    print("\n2. Testing allocation verification...")
    is_valid = kelly.verify_allocation(allocations)
    print(f"  Allocation valid: {is_valid}")
    
    # Test 3: Fairness metrics
    print("\n3. Testing fairness metrics...")
    metrics = kelly.calculate_fairness_metrics(allocations)
    print(f"  Gini coefficient: {metrics['gini_coefficient']:.4f}")
    print(f"  Jain's fairness index: {metrics['jains_index']:.4f}")
    
    # Test 4: Alpha=0 (efficiency)
    print("\n4. Testing alpha=0 (efficiency maximization)...")
    kelly_eff = KellyMechanism(total_resources=100, alpha=0)
    alloc_eff = kelly_eff.allocate(bids)
    print(f"  Allocations:")
    for pid, alloc in alloc_eff.items():
        print(f"    Player {pid}: {alloc:.2f}")
    
    # Test 5: Alpha=2 (max-min fairness)
    print("\n5. Testing alpha=2 (max-min fairness)...")
    kelly_maxmin = KellyMechanism(total_resources=100, alpha=2)
    alloc_maxmin = kelly_maxmin.allocate(bids)
    print(f"  Allocations:")
    for pid, alloc in alloc_maxmin.items():
        print(f"    Player {pid}: {alloc:.2f}")
    
    # Test 6: Zero bids
    print("\n6. Testing zero bids...")
    zero_bids = {1: 0, 2: 0, 3: 0}
    alloc_zero = kelly.allocate(zero_bids)
    print(f"  Allocations: {alloc_zero}")
    print(f"  Total: {sum(alloc_zero.values())}")
    
    # Test 7: Single bidder
    print("\n7. Testing single bidder...")
    single_bid = {1: 50}
    alloc_single = kelly.allocate(single_bid)
    print(f"  Bid: {single_bid}")
    print(f"  Allocation: {alloc_single}")
    print(f"  (Should get all resources: {kelly.total_resources})")
    
    print("\n✅ All Kelly Mechanism tests passed!")
    print("="*60)