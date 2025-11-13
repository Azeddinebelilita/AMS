"""
Utility functions for the Kelly mechanism simulator.
All utility functions are CONCAVE (diminishing returns).
"""
import numpy as np
from typing import Callable


def logarithmic_utility(x: float, alpha: float = 1.0, **kwargs) -> float:
    """
    Logarithmic utility function: U(x) = alpha * log(1 + x)
    
    This is CONCAVE and represents diminishing returns.
    
    Args:
        x: Resource allocation (must be >= 0)
        alpha: Scaling parameter (default: 1.0)
        **kwargs: Additional parameters (ignored)
    
    Returns:
        Utility value
    
    Example:
        >>> logarithmic_utility(0)
        0.0
        >>> logarithmic_utility(10, alpha=1.0)
        2.3978952727983707  # log(11)
    """
    if x < 0:
        raise ValueError(f"Resource allocation must be non-negative, got {x}")
    
    return alpha * np.log(1 + x)


def sqrt_utility(x: float, alpha: float = 1.0, **kwargs) -> float:
    """
    Square root utility: U(x) = alpha * sqrt(x)
    
    Args:
        x: Resource allocation
        alpha: Scaling parameter
    
    Returns:
        Utility value
    
    Example:
        >>> sqrt_utility(4)
        2.0
        >>> sqrt_utility(9, alpha=2.0)
        6.0
    """
    if x < 0:
        return 0.0
    
    return alpha * np.sqrt(x)


def power_utility(x: float, alpha: float = 1.0, beta: float = 0.5, **kwargs) -> float:
    """
    Power utility: U(x) = alpha * x^beta
    
    For CONCAVITY, we need 0 < beta < 1
    
    Args:
        x: Resource allocation
        alpha: Scaling parameter
        beta: Power parameter (must be in (0, 1))
    
    Returns:
        Utility value
    
    Example:
        >>> power_utility(4, alpha=1.0, beta=0.5)
        2.0
    """
    if not (0 < beta < 1):
        raise ValueError(f"Beta must be in (0, 1) for concavity, got {beta}")
    
    if x < 0:
        return 0.0
    
    return alpha * (x ** beta)


def create_utility_function(utility_type: str) -> Callable:
    """
    Factory function to create utility functions.
    
    Args:
        utility_type: Type of utility ("logarithmic", "sqrt", or "power")
    
    Returns:
        Utility function
    
    Example:
        >>> util_func = create_utility_function("logarithmic")
        >>> util_func(10)
        2.3978952727983707
    """
    utility_functions = {
        'logarithmic': logarithmic_utility,
        'sqrt': sqrt_utility,
        'power': power_utility
    }
    
    if utility_type not in utility_functions:
        raise ValueError(
            f"Unknown utility type: {utility_type}. "
            f"Valid options: {list(utility_functions.keys())}"
        )
    
    return utility_functions[utility_type]


# Test the functions if run directly
if __name__ == "__main__":
    print("Testing utility functions...")
    
    # Test logarithmic
    print(f"\nLogarithmic utility:")
    for x in [0, 1, 10, 100]:
        u = logarithmic_utility(x)
        print(f"  U({x}) = {u:.4f}")
    
    # Test sqrt
    print(f"\nSquare root utility:")
    for x in [0, 1, 4, 9, 16]:
        u = sqrt_utility(x)
        print(f"  U({x}) = {u:.4f}")
    
    # Test power
    print(f"\nPower utility (beta=0.5):")
    for x in [0, 1, 4, 9]:
        u = power_utility(x, beta=0.5)
        print(f"  U({x}) = {u:.4f}")
    
    print("\n✅ All utility functions working!")