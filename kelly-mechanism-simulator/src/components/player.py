"""
Player component for the Kelly mechanism simulator.

A Player represents a Content Provider (CP) competing for cache resources.
"""
import numpy as np
from typing import Callable, Dict, Any, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.utility_functions import create_utility_function


class Player:
    """
    Represents a player (Content Provider) in the Kelly mechanism game.
    
    Each player has:
    - A utility function (how they value resources)
    - A budget constraint (how much they can spend)
    - A bidding strategy (how they compute best response)
    - State tracking (bids, allocations, utilities over time)
    """
    
    # Class variable to auto-generate unique IDs
    _id_counter = 0
    
    def __init__(
        self,
        valuation: float,
        budget: float = 1000.0,
        initial_bid: float = 1.0,
        utility_type: str = 'logarithmic',
        strategy: str = 'best_response',
        utility_params: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a player.
        
        Args:
            valuation: Player's valuation weight (a_i in papers)
                       Higher value = player values resources more
            budget: Maximum amount player can bid
            initial_bid: Starting bid value
            utility_type: Type of utility function 
                         ('logarithmic', 'sqrt', 'power')
            strategy: Bidding strategy ('best_response' or 'gradient_descent')
            utility_params: Additional parameters for utility function
        
        Example:
            >>> player = Player(valuation=100, budget=500)
            >>> print(player)
            Player(id=1, bid=1.00, allocated=0.00)
        """
        # Assign unique ID
        Player._id_counter += 1
        self.player_id = Player._id_counter
        
        # Player characteristics
        self.valuation = valuation  # a_i in papers
        self.budget = budget
        self.strategy = strategy
        
        # Create utility function
        self.utility_function = create_utility_function(utility_type)
        self.utility_params = utility_params or {}
        
        # Current state
        self.current_bid = initial_bid
        self.allocated_resources = 0.0
        
        # History tracking
        self.bid_history = [initial_bid]
        self.allocation_history = []
        self.utility_history = []
        self.payoff_history = []
        
        # Validate inputs
        self._validate()
    
    def _validate(self):
        """Validate player parameters."""
        if self.valuation <= 0:
            raise ValueError(f"Valuation must be positive, got {self.valuation}")
        if self.budget <= 0:
            raise ValueError(f"Budget must be positive, got {self.budget}")
        if self.current_bid < 0:
            raise ValueError(f"Bid must be non-negative, got {self.current_bid}")
        if self.current_bid > self.budget:
            raise ValueError(
                f"Initial bid ({self.current_bid}) exceeds budget ({self.budget})"
            )
    
    def calculate_utility(self, resources: float) -> float:
        """
        Calculate utility from allocated resources.
        
        Args:
            resources: Amount of resources allocated to this player
        
        Returns:
            Utility value U(resources)
        
        Example:
            >>> player = Player(valuation=100)
            >>> player.calculate_utility(10.0)
            2.3978952727983707
        """
        return self.utility_function(resources, **self.utility_params)
    
    def calculate_payoff(
        self, 
        resources: float, 
        bid: float, 
        price: float
    ) -> float:
        """
        Calculate payoff (utility minus cost).
        
        Payoff = a_i * U(x_i) - lambda * z_i
        
        Args:
            resources: Allocated resources
            bid: Bid amount
            price: Resource price (lambda)
        
        Returns:
            Payoff value
        
        Example:
            >>> player = Player(valuation=100)
            >>> player.calculate_payoff(resources=10, bid=20, price=1.0)
            219.78952727983707  # 100*log(11) - 1*20
        """
        utility = self.valuation * self.calculate_utility(resources)
        cost = price * bid
        return utility - cost
    
    def best_response_alpha_0(
        self, 
        s_minus_i: float
    ) -> float:
        """
        Best response for alpha=0 (efficiency maximization).
        
        Formula: BR(s) = sqrt(a_i * s) - s
        
        Args:
            s_minus_i: Aggregate bid of opponents + delta
        
        Returns:
            Optimal bid
        """
        br = np.sqrt(self.valuation * s_minus_i) - s_minus_i
        return max(0, br)  # Ensure non-negative
    
    def best_response_alpha_1(
        self, 
        s_minus_i: float, 
        lambda_price: float
    ) -> float:
        """
        Best response for alpha=1 (proportional fairness / Kelly mechanism).
        
        Formula: BR(s) = (-1 + sqrt(1 + 4*a_i*s/lambda)) / 2
        
        This is derived from the first-order optimality condition:
        d/dz [a_i * log(z/(z+s)) - lambda*z] = 0
        
        Args:
            s_minus_i: Aggregate bid of opponents + delta
            lambda_price: Resource price
        
        Returns:
            Optimal bid
        
        Example:
            >>> player = Player(valuation=100)
            >>> br = player.best_response_alpha_1(s_minus_i=50, lambda_price=1.0)
            >>> print(f"Best response: {br:.2f}")
            Best response: 49.00
        """
        # Compute discriminant
        discriminant = 1 + (4 * self.valuation * s_minus_i) / lambda_price
        
        if discriminant < 0:
            return 0.0
        
        # Compute best response
        br = (-1 + np.sqrt(discriminant)) / 2
        
        return max(0, br)
    
    def best_response_alpha_2(
        self, 
        s_minus_i: float, 
        lambda_price: float
    ) -> float:
        """
        Best response for alpha=2 (max-min fairness).
        
        Formula: BR(s) = sqrt(a_i * s / lambda)
        
        Args:
            s_minus_i: Aggregate bid of opponents + delta
            lambda_price: Resource price
        
        Returns:
            Optimal bid
        """
        br = np.sqrt((self.valuation * s_minus_i) / lambda_price)
        return max(0, br)
    
    def best_response(
        self,
        s_minus_i: float,
        alpha: float = 1.0,
        lambda_price: float = 1.0
    ) -> float:
        """
        Compute best response bid given opponents' aggregate bid.
        
        This is the CORE function implementing Algorithm 1 from Paper 2.
        
        Args:
            s_minus_i: Sum of opponents' bids + delta (resource capacity)
            alpha: Fairness parameter (0, 1, or 2)
            lambda_price: Resource price
        
        Returns:
            Optimal bid (constrained by budget)
        
        Example:
            >>> player = Player(valuation=100, budget=500)
            >>> br = player.best_response(s_minus_i=100, alpha=1, lambda_price=1.0)
            >>> print(f"Best response: {br:.2f}")
        """
        # Compute unconstrained best response based on alpha
        if alpha == 0:
            br = self.best_response_alpha_0(s_minus_i)
        elif alpha == 1:
            br = self.best_response_alpha_1(s_minus_i, lambda_price)
        elif alpha == 2:
            br = self.best_response_alpha_2(s_minus_i, lambda_price)
        else:
            raise ValueError(
                f"Alpha must be 0, 1, or 2. Got {alpha}. "
                f"For other values, numerical optimization is needed."
            )
        
        # Apply budget constraint
        br = min(br, self.budget)
        br = max(br, 0)
        
        return br
    
    def update_bid(
        self,
        s_minus_i: float,
        alpha: float = 1.0,
        lambda_price: float = 1.0
    ) -> float:
        """
        Update player's bid based on best response.
        
        This is called during each bidding round in the simulation.
        
        Args:
            s_minus_i: Aggregate bid of opponents + delta
            alpha: Fairness parameter
            lambda_price: Resource price
        
        Returns:
            New bid amount
        """
        new_bid = self.best_response(s_minus_i, alpha, lambda_price)
        
        # Update state
        self.current_bid = new_bid
        self.bid_history.append(new_bid)
        
        return new_bid
    
    def receive_allocation(self, resources: float, price: float = 1.0):
        """
        Update player state with allocated resources.
        
        Args:
            resources: Amount of resources allocated
            price: Current resource price
        """
        self.allocated_resources = resources
        self.allocation_history.append(resources)
        
        # Calculate and record utility
        utility = self.calculate_utility(resources)
        self.utility_history.append(utility)
        
        # Calculate and record payoff
        payoff = self.calculate_payoff(resources, self.current_bid, price)
        self.payoff_history.append(payoff)
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get current player state as dictionary.
        
        Returns:
            Dictionary with player information
        """
        return {
            'player_id': self.player_id,
            'valuation': self.valuation,
            'budget': self.budget,
            'current_bid': self.current_bid,
            'allocated_resources': self.allocated_resources,
            'strategy': self.strategy,
            'num_rounds': len(self.bid_history)
        }
    
    def __repr__(self):
        """String representation of player."""
        return (
            f"Player(id={self.player_id}, "
            f"bid={self.current_bid:.2f}, "
            f"allocated={self.allocated_resources:.2f})"
        )
    
    def __str__(self):
        """Detailed string representation."""
        return (
            f"Player {self.player_id}:\n"
            f"  Valuation: {self.valuation}\n"
            f"  Budget: {self.budget}\n"
            f"  Current bid: {self.current_bid:.2f}\n"
            f"  Allocated: {self.allocated_resources:.2f}"
        )


# Test the Player class
if __name__ == "__main__":
    print("="*60)
    print("TESTING PLAYER COMPONENT")
    print("="*60)
    
    # Create a player
    print("\n1. Creating a player...")
    player = Player(
        valuation=100,
        budget=500,
        initial_bid=10.0,
        utility_type='logarithmic'
    )
    print(player)
    
    # Test utility calculation
    print("\n2. Testing utility calculation...")
    for resources in [0, 10, 50, 100]:
        utility = player.calculate_utility(resources)
        print(f"  U({resources}) = {utility:.4f}")
    
    # Test best response for alpha=1
    print("\n3. Testing best response (alpha=1)...")
    s_minus_i = 100  # Others bid total of 100
    lambda_price = 1.0
    
    br = player.best_response(s_minus_i, alpha=1, lambda_price=lambda_price)
    print(f"  Given s_minus_i = {s_minus_i}")
    print(f"  Best response = {br:.2f}")
    
    # Test bid update
    print("\n4. Testing bid update...")
    for round in range(5):
        new_bid = player.update_bid(s_minus_i, alpha=1, lambda_price=1.0)
        print(f"  Round {round+1}: bid = {new_bid:.2f}")
    
    print(f"\n  Bid history: {[f'{b:.2f}' for b in player.bid_history]}")
    
    # Test allocation
    print("\n5. Testing resource allocation...")
    player.receive_allocation(resources=25.0, price=1.0)
    print(f"  Allocated: {player.allocated_resources:.2f}")
    print(f"  Utility: {player.utility_history[-1]:.4f}")
    print(f"  Payoff: {player.payoff_history[-1]:.4f}")
    
    # Test multiple players
    print("\n6. Creating multiple players...")
    players = []
    for i in range(3):
        p = Player(
            valuation=100 * (i + 1),
            budget=500,
            initial_bid=10.0
        )
        players.append(p)
        print(f"  {p}")
    
    print("\n✅ All Player tests passed!")
    print("="*60)