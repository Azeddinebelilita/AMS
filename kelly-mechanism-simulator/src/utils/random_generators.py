"""
Random number generators for event-driven simulation.
Generates arrival and departure events using exponential distributions.
"""
import numpy as np


class ExponentialGenerator:
    """
    Generates exponentially distributed random variables.
    
    Used for:
    - Inter-arrival times (time between player arrivals)
    - Service times (time until player departure)
    """
    
    def __init__(self, rate: float, seed: int = None):
        """
        Initialize exponential random generator.
        
        Args:
            rate: Rate parameter (lambda)
                  For arrivals: λ = arrival_rate (players/second)
                  Mean inter-arrival time = 1/λ
            seed: Random seed for reproducibility
        
        Example:
            >>> gen = ExponentialGenerator(rate=0.5, seed=42)
            >>> # Generates inter-arrival times with mean = 1/0.5 = 2 seconds
            >>> times = [gen.generate() for _ in range(5)]
        """
        if rate <= 0:
            raise ValueError(f"Rate must be positive, got {rate}")
        
        self.rate = rate
        self.mean = 1.0 / rate  # Mean of exponential distribution
        self.rng = np.random.RandomState(seed)
    
    def generate(self) -> float:
        """
        Generate a single random value.
        
        Returns:
            Random value from exponential distribution
        
        Example:
            >>> gen = ExponentialGenerator(rate=0.5)
            >>> gen.generate()
            1.8567...  # Random time
        """
        return self.rng.exponential(self.mean)
    
    def generate_many(self, n: int) -> np.ndarray:
        """
        Generate multiple random values.
        
        Args:
            n: Number of values to generate
        
        Returns:
            Array of random values
        """
        return self.rng.exponential(self.mean, size=n)


class PoissonGenerator:
    """
    Generates Poisson distributed random variables.
    
    Used for counting events in a fixed time interval.
    """
    
    def __init__(self, rate: float, seed: int = None):
        """
        Initialize Poisson generator.
        
        Args:
            rate: Rate parameter (lambda)
            seed: Random seed
        """
        if rate <= 0:
            raise ValueError(f"Rate must be positive, got {rate}")
        
        self.rate = rate
        self.rng = np.random.RandomState(seed)
    
    def generate(self) -> int:
        """Generate a single random count."""
        return self.rng.poisson(self.rate)
    
    def generate_many(self, n: int) -> np.ndarray:
        """Generate multiple random counts."""
        return self.rng.poisson(self.rate, size=n)


# Test the generators
if __name__ == "__main__":
    print("="*60)
    print("TESTING RANDOM GENERATORS")
    print("="*60)
    
    # Test Exponential Generator
    print("\n1. Testing Exponential Generator (arrival rate λ=0.5)...")
    exp_gen = ExponentialGenerator(rate=0.5, seed=42)
    
    print(f"   Mean inter-arrival time: {exp_gen.mean:.2f} seconds")
    print(f"   Sample inter-arrival times:")
    for i in range(5):
        time = exp_gen.generate()
        print(f"     Arrival {i+1}: {time:.2f} seconds")
    
    # Generate many and compute statistics
    print("\n2. Generating 1000 samples...")
    samples = exp_gen.generate_many(1000)
    print(f"   Theoretical mean: {exp_gen.mean:.2f}")
    print(f"   Sample mean: {samples.mean():.2f}")
    print(f"   Sample std: {samples.std():.2f}")
    
    # Test Poisson Generator
    print("\n3. Testing Poisson Generator (λ=3)...")
    poisson_gen = PoissonGenerator(rate=3, seed=42)
    
    print(f"   Sample counts:")
    for i in range(5):
        count = poisson_gen.generate()
        print(f"     Event {i+1}: {count} occurrences")
    
    print("\n✅ All random generators working!")
    print("="*60)