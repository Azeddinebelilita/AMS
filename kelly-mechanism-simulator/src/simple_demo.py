"""
Simple demonstration of the Kelly mechanism with fixed players.

This is a MINIMAL working example showing convergence to Nash equilibrium.
No arrivals/departures yet - just pure bidding dynamics.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from components.player import Player
from components.kelly_mechanism import KellyMechanism


def run_simple_simulation(
    num_players: int = 3,
    total_resources: float = 100.0,
    alpha: float = 2.0,
    lambda_price: float = 1.0,
    max_iterations: int = 50,
    convergence_threshold: float = 1e-3
):
    """
    Run a simple Kelly mechanism simulation with fixed players.
    
    This implements Synchronous Best Response Dynamics (SBRD)
    from Algorithm 1 in Paper 2.
    
    Args:
        num_players: Number of competing players
        total_resources: Total cache/resources available (delta)
        alpha: Fairness parameter (0, 1, or 2)
        lambda_price: Resource price
        max_iterations: Maximum bidding rounds
        convergence_threshold: Stop when bid changes < this
    
    Returns:
        Dictionary with simulation results
    """
    print("="*70)
    print("KELLY MECHANISM SIMULATION - SYNCHRONOUS BEST RESPONSE DYNAMICS")
    print("="*70)
    print(f"\nParameters:")
    print(f"  Players: {num_players}")
    print(f"  Total resources (δ): {total_resources}")
    print(f"  Fairness parameter (α): {alpha}")
    print(f"  Price (λ): {lambda_price}")
    print(f"  Max iterations: {max_iterations}")
    print(f"  Convergence threshold: {convergence_threshold}")
    
    # Create players with different valuations
    print(f"\n{'='*70}")
    print("INITIALIZING PLAYERS")
    print(f"{'='*70}")
    
    players = []
    for i in range(num_players):
        # Different valuations: 100, 200, 300, ...
        valuation = 100 * (i + 1)
        
        player = Player(
            valuation=valuation,
            budget=1000.0,
            initial_bid=10.0,
            utility_type='logarithmic'
        )
        players.append(player)
        print(f"  Player {player.player_id}: valuation={valuation}, budget={player.budget}")
    
    # Create Kelly mechanism
    kelly = KellyMechanism(total_resources=total_resources, alpha=alpha)
    
    # Track convergence
    bid_history = []
    allocation_history = []
    converged = False
    convergence_iteration = None
    
    print(f"\n{'='*70}")
    print("RUNNING BIDDING ROUNDS")
    print(f"{'='*70}")
    
    # Main simulation loop (Algorithm 1 from Paper 2)
    for t in range(max_iterations):
        # Get current bids
        current_bids = {p.player_id: p.current_bid for p in players}
        bid_history.append(current_bids.copy())
        
        # Allocate resources using Kelly mechanism
        allocations = kelly.allocate(current_bids)
        allocation_history.append(allocations.copy())
        
        # Update players with their allocations
        for player in players:
            if player.player_id in allocations:
                player.receive_allocation(allocations[player.player_id], lambda_price)
        
        # Print current state
        if t < 5 or t % 10 == 0:
            print(f"\nIteration {t}:")
            total_bid = sum(current_bids.values())
            print(f"  Total bids: {total_bid:.2f}")
            for player in players:
                print(f"    Player {player.player_id}: "
                      f"bid={player.current_bid:.2f}, "
                      f"allocated={player.allocated_resources:.2f}")
        
        # Each player computes best response for next round
        new_bids = []
        for player in players:
            # Compute s_{-i} = sum of other players' bids + delta
            others_bids = sum(current_bids.values()) - current_bids[player.player_id]
            s_minus_i = others_bids + total_resources
            
            # Compute and update bid
            new_bid = player.update_bid(s_minus_i, alpha, lambda_price)
            new_bids.append(new_bid)
        
        # Check convergence
        if t > 0:
            prev_bids = np.array(list(bid_history[-1].values()))
            curr_bids = np.array(new_bids)
            change = np.linalg.norm(curr_bids - prev_bids)
            
            if change < convergence_threshold:
                if not converged:
                    converged = True
                    convergence_iteration = t + 1
                    print(f"\n{'='*70}")
                    print(f"🎯 CONVERGED at iteration {convergence_iteration}!")
                    print(f"   Bid change: {change:.6f} < {convergence_threshold}")
                    print(f"{'='*70}")
                    break
    
    # Final state
    print(f"\n{'='*70}")
    print("FINAL EQUILIBRIUM")
    print(f"{'='*70}")
    
    final_bids = {p.player_id: p.current_bid for p in players}
    final_allocations = kelly.allocate(final_bids)
    
    print(f"\nFinal bids:")
    for pid, bid in final_bids.items():
        print(f"  Player {pid}: {bid:.2f}")
    
    print(f"\nFinal allocations:")
    for pid, alloc in final_allocations.items():
        print(f"  Player {pid}: {alloc:.2f} ({alloc/total_resources*100:.1f}%)")
    
    print(f"\nTotal allocated: {sum(final_allocations.values()):.2f} / {total_resources}")
    
    # Fairness metrics
    metrics = kelly.calculate_fairness_metrics(final_allocations)
    print(f"\nFairness metrics:")
    print(f"  Gini coefficient: {metrics['gini_coefficient']:.4f}")
    print(f"  Jain's index: {metrics['jains_index']:.4f}")
    
    # Return results
    return {
        'players': players,
        'bid_history': bid_history,
        'allocation_history': allocation_history,
        'converged': converged,
        'convergence_iteration': convergence_iteration,
        'final_bids': final_bids,
        'final_allocations': final_allocations,
        'fairness_metrics': metrics
    }


def plot_convergence(results):
    """
    Plot bid convergence over time (reproduces Figure 2 from papers).
    
    Args:
        results: Dictionary from run_simple_simulation()
    """
    bid_history = results['bid_history']
    players = results['players']
    
    # Convert to arrays
    iterations = range(len(bid_history))
    
    plt.figure(figsize=(10, 6))
    
    # Plot each player's bid trajectory
    for player in players:
        bids = [bid_history[t][player.player_id] for t in iterations]
        plt.plot(iterations, bids, 
                marker='o', 
                markersize=4,
                label=f'Player {player.player_id} (a={player.valuation})',
                linewidth=2)
    
    # Mark convergence point
    if results['converged']:
        conv_iter = results['convergence_iteration']
        plt.axvline(x=conv_iter, color='red', linestyle='--', 
                   label=f'Convergence (t={conv_iter})', linewidth=2)
    
    plt.xlabel('Iteration (t)', fontsize=12)
    plt.ylabel('Bid z_i(t)', fontsize=12)
    plt.title('SBRD Convergence to Nash Equilibrium', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig('convergence_plot.png', dpi=150)
    print(f"\n📊 Plot saved as 'convergence_plot.png'")
    
    plt.show()


if __name__ == "__main__":
    # Run simulation
    results = run_simple_simulation(
        num_players=3,
        total_resources=100.0,
        alpha=1,  # Proportional fairness (Kelly mechanism)
        lambda_price=1.0,
        max_iterations=50
    )
    
    # Plot results
    plot_convergence(results)
    
    print(f"\n{'='*70}")
    print("✅ SIMULATION COMPLETE!")
    print(f"{'='*70}")