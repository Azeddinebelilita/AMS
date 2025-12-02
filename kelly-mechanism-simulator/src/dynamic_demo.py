"""
Enhanced dynamic demo with separate, clearer visualizations.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from components.event_handler import EventHandler


def run_dynamic_simulation(
    total_resources: float = 100.0,
    arrival_rate: float = 1.0,
    departure_rate: float = 0.2,
    num_initial_players: int = 5,
    simulation_time: float = 100.0,
    bidding_interval: float = 1.0,
    alpha: float = 1.0,
    seed: int = 42
):
    """Run dynamic simulation with arrivals and departures."""
    print("="*70)
    print("DYNAMIC KELLY MECHANISM SIMULATION")
    print("="*70)
    print(f"\nParameters:")
    print(f"  Total resources: {total_resources}")
    print(f"  Arrival rate (λ): {arrival_rate}/time")
    print(f"  Departure rate (μ): {departure_rate}/time")
    print(f"  Expected E[N]: {arrival_rate/departure_rate:.2f}")
    print(f"  Initial players: {num_initial_players}")
    print(f"  Simulation time: {simulation_time}")
    print(f"  Alpha (fairness): {alpha}")
    
    handler = EventHandler(
        total_resources=total_resources,
        arrival_rate=arrival_rate,
        departure_rate=departure_rate,
        num_initial_players=num_initial_players,
        simulation_time=simulation_time,
        bidding_interval=bidding_interval,
        alpha=alpha,
        seed=seed
    )
    
    results = handler.run()
    
    print("\n" + "="*70)
    print("SIMULATION RESULTS")
    print("="*70)
    
    events = results['events']
    arrivals = [e for e in events if e['type'] == 'arrival']
    departures = [e for e in events if e['type'] == 'departure']
    
    print(f"\nEvents:")
    print(f"  Total arrivals: {len(arrivals)}")
    print(f"  Total departures: {len(departures)}")
    print(f"  Net change: {len(arrivals) - len(departures)}")
    
    if results['player_counts']:
        counts = [pc['count'] for pc in results['player_counts']]
        print(f"\nPlayer population:")
        print(f"  Min: {min(counts)}")
        print(f"  Max: {max(counts)}")
        print(f"  Average: {np.mean(counts):.2f}")
        print(f"  Final: {counts[-1]}")
    
    print(f"\nBidding rounds: {len(results['market_states'])}")
    
    return results


def extract_player_bid_histories(results):
    """Extract individual player bid histories."""
    market_states = results['market_states']
    events = results['events']
    
    player_histories = {}
    player_lifetimes = {}
    
    for event in events:
        if 'player_id' not in event:
            continue
            
        player_id = event['player_id']
        
        if event['type'] == 'arrival':
            player_lifetimes[player_id] = {
                'arrival': event['time'],
                'departure': None
            }
        elif event['type'] == 'departure':
            if player_id in player_lifetimes:
                player_lifetimes[player_id]['departure'] = event['time']
    
    for state in market_states:
        time = state['time']
        bids = state['bids']
        
        for player_id, bid in bids.items():
            if player_id not in player_histories:
                player_histories[player_id] = {
                    'times': [],
                    'bids': [],
                    'lifetime': player_lifetimes. get(player_id, {
                        'arrival': 0,
                        'departure': None
                    })
                }
            
            player_histories[player_id]['times'].append(time)
            player_histories[player_id]['bids'].append(bid)
    
    return player_histories


def plot_1_population_dynamics(results):
    """Plot 1: Player population over time."""
    events = results['events']
    
    plt.figure(figsize=(12, 6))
    
    times = [e['time'] for e in events]
    counts = [e['num_players'] for e in events]
    
    plt.plot(times, counts, 'b-', linewidth=3, label='Active Players', alpha=0.8)
    plt.fill_between(times, counts, alpha=0.3)
    
    arrivals = [e for e in events if e['type'] == 'arrival']
    departures = [e for e in events if e['type'] == 'departure']
    
    if arrivals:
        arrival_times = [e['time'] for e in arrivals]
        arrival_counts = [e['num_players'] for e in arrivals]
        plt.scatter(arrival_times, arrival_counts, 
                   color='green', marker='^', s=120, 
                   label=f'Arrivals ({len(arrivals)} total)', 
                   zorder=5, edgecolors='black', linewidth=1)
    
    if departures:
        dep_times = [e['time'] for e in departures]
        dep_counts = [e['num_players'] for e in departures]
        plt.scatter(dep_times, dep_counts, 
                   color='red', marker='v', s=120, 
                   label=f'Departures ({len(departures)} total)', 
                   zorder=5, edgecolors='black', linewidth=1)
    
    expected_n = results. get('expected_n', 5.0)
    plt.axhline(y=expected_n, color='purple', linestyle='--', 
               linewidth=2, label=f'Expected E[N]={expected_n:.1f}', alpha=0.7)
    
    plt.xlabel('Time (units)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Active Players', fontsize=14, fontweight='bold')
    plt. title('Player Population Dynamics Over Time', 
             fontsize=16, fontweight='bold', pad=20)
    plt. legend(fontsize=12, loc='upper right', framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    plt.savefig('plot_1_population_dynamics.png', dpi=200, bbox_inches='tight')
    print("📊 Plot 1 saved: plot_1_population_dynamics. png")
    plt.show()


def plot_2_total_market_activity(results):
    """Plot 2: Total market bids and resource utilization."""
    market_states = results['market_states']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    if market_states:
        times = [ms['time'] for ms in market_states]
        total_bids = [ms['total_bids'] for ms in market_states]
        
        ax1.plot(times, total_bids, 'darkorange', linewidth=3, alpha=0.8)
        ax1.fill_between(times, total_bids, alpha=0.3, color='orange')
        
        ax1.set_ylabel('Total Market Bids (€)', fontsize=14, fontweight='bold')
        ax1. set_title('Market Activity: Total Bids Over Time', 
                     fontsize=16, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        avg_bids = np.mean(total_bids)
        ax1.axhline(y=avg_bids, color='red', linestyle='--', 
                   linewidth=2, label=f'Average={avg_bids:.0f}€', alpha=0.7)
        ax1.legend(fontsize=12)
    
    if market_states:
        utilizations = [sum(ms['allocations'].values()) for ms in market_states]
        
        ax2.plot(times, utilizations, 'green', linewidth=3, alpha=0.8)
        ax2.fill_between(times, utilizations, alpha=0.3, color='green')
        ax2.axhline(y=100, color='red', linestyle='--', 
                   linewidth=3, label='Total Capacity (100%)', alpha=0.8)
        
        ax2.set_xlabel('Time (units)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Resources Allocated (%)', fontsize=14, fontweight='bold')
        ax2.set_title('Resource Utilization Over Time', 
                     fontsize=16, fontweight='bold', pad=15)
        ax2.legend(fontsize=12)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        avg_util = np.mean(utilizations)
        ax2.text(0.02, 0.95, f'Average Utilization: {avg_util:.1f}%',
                transform=ax2.transAxes, fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plot_2_market_activity.png', dpi=200, bbox_inches='tight')
    print("📊 Plot 2 saved: plot_2_market_activity.png")
    plt.show()


def plot_3_individual_player_bids(results, max_players=10):
    """Plot 3: Individual player bid evolution."""
    player_histories = extract_player_bid_histories(results)
    
    players_by_duration = sorted(
        player_histories.items(),
        key=lambda x: len(x[1]['times']),
        reverse=True
    )
    
    players_to_plot = players_by_duration[:max_players]
    
    plt.figure(figsize=(14, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, len(players_to_plot))))
    
    for idx, (player_id, history) in enumerate(players_to_plot):
        times = history['times']
        bids = history['bids']
        
        if len(times) > 0:
            color = colors[idx % len(colors)]
            
            plt.plot(times, bids, 
                    color=color, 
                    linewidth=2.5, 
                    alpha=0.9,
                    label=f'Player {player_id} ({len(times)} rounds)')
            
            plt.scatter([times[0]], [bids[0]], 
                       color=color, 
                       marker='o', 
                       s=150, 
                       edgecolors='black',
                       linewidth=2,
                       zorder=10)
            
            if history['lifetime']['departure'] is not None:
                plt.scatter([times[-1]], [bids[-1]], 
                           color=color, 
                           marker='X', 
                           s=200, 
                           edgecolors='black',
                           linewidth=2,
                           zorder=10)
    
    plt.xlabel('Time (units)', fontsize=14, fontweight='bold')
    plt.ylabel('Bid Amount (€)', fontsize=14, fontweight='bold')
    plt.title(f'Individual Player Bid Evolution (Top {len(players_to_plot)} by Duration)', 
             fontsize=16, fontweight='bold', pad=20)
    
    plt.legend(fontsize=10, loc='upper left', ncol=2, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    total_players = len(player_histories)
    plt.text(0.98, 0.02, 
            f'○ = Player Arrival\n✕ = Player Departure\n\nTotal Unique Players: {total_players}',
            transform=plt.gca().transAxes,
            fontsize=11,
            verticalalignment='bottom',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plot_3_player_bids.png', dpi=200, bbox_inches='tight')
    print("📊 Plot 3 saved: plot_3_player_bids.png")
    plt.show()


def plot_4_bid_distribution_histogram(results):
    """Plot 4: Distribution of final bids."""
    market_states = results['market_states']
    
    if not market_states:
        return
    
    final_state = market_states[-1]
    final_bids = list(final_state['bids']. values())
    
    plt. figure(figsize=(10, 6))
    
    plt.hist(final_bids, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    
    mean_bid = np.mean(final_bids)
    median_bid = np.median(final_bids)
    
    plt.axvline(mean_bid, color='red', linestyle='--', linewidth=2, 
               label=f'Mean = {mean_bid:.2f}€')
    plt.axvline(median_bid, color='green', linestyle='--', linewidth=2, 
               label=f'Median = {median_bid:.2f}€')
    
    plt.xlabel('Bid Amount (€)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Players', fontsize=14, fontweight='bold')
    plt.title('Distribution of Final Player Bids', 
             fontsize=16, fontweight='bold', pad=20)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    plt.tight_layout()
    plt.savefig('plot_4_bid_distribution.png', dpi=200, bbox_inches='tight')
    print("📊 Plot 4 saved: plot_4_bid_distribution.png")
    plt.show()


def plot_5_event_timeline(results):
    """Plot 5: Timeline of arrival/departure events."""
    events = results['events']
    
    arrivals = [e for e in events if e['type'] == 'arrival']
    departures = [e for e in events if e['type'] == 'departure']
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    if arrivals:
        arrival_times = [e['time'] for e in arrivals]
        arrival_y = [1] * len(arrival_times)
        ax.scatter(arrival_times, arrival_y, 
                  color='green', marker='^', s=100, 
                  label='Arrivals', alpha=0.7, edgecolors='black')
    
    if departures:
        dep_times = [e['time'] for e in departures]
        dep_y = [0] * len(dep_times)
        ax.scatter(dep_times, dep_y, 
                  color='red', marker='v', s=100, 
                  label='Departures', alpha=0.7, edgecolors='black')
    
    ax.set_xlabel('Time (units)', fontsize=14, fontweight='bold')
    ax. set_yticks([0, 1])
    ax. set_yticklabels(['Departures', 'Arrivals'], fontsize=12)
    ax.set_title('Timeline of Player Arrival and Departure Events', 
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    stats_text = f'Total Arrivals: {len(arrivals)}\nTotal Departures: {len(departures)}\nNet Change: {len(arrivals) - len(departures)}'
    ax.text(0.98, 0.5, stats_text,
           transform=ax.transAxes,
           fontsize=12,
           verticalalignment='center',
           horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plot_5_event_timeline.png', dpi=200, bbox_inches='tight')
    print("📊 Plot 5 saved: plot_5_event_timeline.png")
    plt.show()


if __name__ == "__main__":
    results = run_dynamic_simulation(
        total_resources=100.0,
        arrival_rate=1.0,
        departure_rate=0.2,
        num_initial_players=5,
        simulation_time=100.0,
        bidding_interval=1.0,
        alpha=1,
        seed=42
    )
    
    results['expected_n'] = 1.0 / 0.2
    
    print("\n" + "="*70)
    print("Creating separate enhanced visualizations...")
    print("="*70)
    
    plot_1_population_dynamics(results)
    plot_2_total_market_activity(results)
    plot_3_individual_player_bids(results, max_players=10)
    plot_4_bid_distribution_histogram(results)
    plot_5_event_timeline(results)
    
    print("\n" + "="*70)
    print("✅ ALL PLOTS CREATED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated files:")
    print("  1. plot_1_population_dynamics.png")
    print("  2. plot_2_market_activity.png")
    print("  3. plot_3_player_bids.png")
    print("  4. plot_4_bid_distribution.png")
    print("  5. plot_5_event_timeline.png")
    print("="*70)