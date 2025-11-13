"""
Dynamic simulation demo with arrivals and departures.
Enhanced with individual player bid tracking.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
                    'lifetime': player_lifetimes.get(player_id, {
                        'arrival': 0,
                        'departure': None
                    })
                }
            
            player_histories[player_id]['times'].append(time)
            player_histories[player_id]['bids'].append(bid)
    
    return player_histories


def plot_dynamic_results(results):
    """Visualize dynamic simulation results."""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 1, figure=fig, hspace=0.3)
    
    events = results['events']
    market_states = results['market_states']
    player_histories = extract_player_bid_histories(results)
    
    # Panel 1: Player Population
    ax1 = fig.add_subplot(gs[0, 0])
    
    times = [e['time'] for e in events]
    counts = [e['num_players'] for e in events]
    
    ax1.plot(times, counts, 'b-', linewidth=2, label='Active Players')
    ax1.fill_between(times, counts, alpha=0.3)
    
    arrivals = [e for e in events if e['type'] == 'arrival']
    departures = [e for e in events if e['type'] == 'departure']
    
    if arrivals:
        arrival_times = [e['time'] for e in arrivals]
        arrival_counts = [e['num_players'] for e in arrivals]
        ax1.scatter(arrival_times, arrival_counts, 
                   color='green', marker='^', s=100, 
                   label='Arrivals', zorder=5)
    
    if departures:
        dep_times = [e['time'] for e in departures]
        dep_counts = [e['num_players'] for e in departures]
        ax1.scatter(dep_times, dep_counts, 
                   color='red', marker='v', s=100, 
                   label='Departures', zorder=5)
    
    ax1.set_xlabel('Time', fontsize=12)
    ax1.set_ylabel('Number of Players', fontsize=12)
    ax1.set_title('Player Population Dynamics', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Individual Player Bids
    ax2 = fig.add_subplot(gs[1, 0])
    
    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(player_histories))))
    
    for idx, (player_id, history) in enumerate(sorted(player_histories.items())):
        times = history['times']
        bids = history['bids']
        
        if len(times) > 0:
            color = colors[idx % len(colors)]
            
            ax2.plot(times, bids, 
                    color=color, 
                    linewidth=2, 
                    alpha=0.7,
                    label=f'Player {player_id}')
            
            ax2.scatter([times[0]], [bids[0]], 
                       color=color, 
                       marker='o', 
                       s=100, 
                       edgecolors='black',
                       linewidth=2,
                       zorder=10)
            
            if history['lifetime']['departure'] is not None:
                ax2.scatter([times[-1]], [bids[-1]], 
                           color=color, 
                           marker='x', 
                           s=150, 
                           linewidth=3,
                           zorder=10)
    
    ax2.set_xlabel('Time', fontsize=12)
    ax2.set_ylabel('Bid Amount', fontsize=12)
    ax2.set_title('Individual Player Bid Trajectories', fontsize=14, fontweight='bold')
    
    handles, labels = ax2.get_legend_handles_labels()
    if len(handles) > 10:
        ax2.legend(handles[:10], labels[:10], 
                  fontsize=8, 
                  loc='upper left',
                  ncol=2,
                  title=f'Showing 10/{len(handles)} players')
    else:
        ax2.legend(fontsize=8, loc='upper left', ncol=2)
    
    ax2.grid(True, alpha=0.3)
    
    ax2.text(0.02, 0.98, 
            '○ = Player arrival\n✕ = Player departure',
            transform=ax2.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Panel 3: Total Bids
    ax3 = fig.add_subplot(gs[2, 0])
    
    if market_states:
        bid_times = [ms['time'] for ms in market_states]
        total_bids = [ms['total_bids'] for ms in market_states]
        
        ax3.plot(bid_times, total_bids, 'orange', linewidth=2)
        ax3.fill_between(bid_times, total_bids, alpha=0.3, color='orange')
        
        ax3.set_xlabel('Time', fontsize=12)
        ax3.set_ylabel('Total Bids', fontsize=12)
        ax3.set_title('Market Activity (Total Bids)', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
    
    # Panel 4: Resource Utilization
    ax4 = fig.add_subplot(gs[3, 0])
    
    if market_states:
        util_times = [ms['time'] for ms in market_states]
        utilizations = [sum(ms['allocations'].values()) for ms in market_states]
        
        ax4.plot(util_times, utilizations, 'green', linewidth=2)
        ax4.fill_between(util_times, utilizations, alpha=0.3, color='green')
        ax4.axhline(y=100, color='red', linestyle='--', 
                   label='Total Capacity', linewidth=2)
        
        ax4.set_xlabel('Time', fontsize=12)
        ax4.set_ylabel('Resources Allocated', fontsize=12)
        ax4.set_title('Resource Utilization', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Dynamic Kelly Mechanism Simulation - Complete Analysis', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('dynamic_simulation_enhanced.png', dpi=150, bbox_inches='tight')
    print("\n📊 Enhanced plot saved as 'dynamic_simulation_enhanced.png'")
    plt.show()


def plot_player_bids_detailed(results, max_players_to_show=15):
    """Create detailed plot for player bid trajectories."""
    player_histories = extract_player_bid_histories(results)
    
    if not player_histories:
        print("⚠️  No player histories to plot")
        return
    
    players_by_duration = sorted(
        player_histories.items(),
        key=lambda x: len(x[1]['times']),
        reverse=True
    )
    
    players_to_plot = players_by_duration[:max_players_to_show]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(players_to_plot))))
    
    for idx, (player_id, history) in enumerate(players_to_plot):
        times = history['times']
        bids = history['bids']
        
        if len(times) > 0:
            color = colors[idx % len(colors)]
            
            ax.plot(times, bids, 
                   color=color, 
                   linewidth=2.5, 
                   alpha=0.8,
                   label=f'Player {player_id}',
                   marker='o',
                   markersize=3,
                   markevery=max(1, len(times)//20))
    
    ax.set_xlabel('Time', fontsize=14)
    ax.set_ylabel('Bid Amount', fontsize=14)
    ax.set_title(f'Individual Player Bid Evolution (Top {len(players_to_plot)} by Duration)', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=9, loc='best', ncol=3)
    ax.grid(True, alpha=0.3)
    
    stats_text = f"Total unique players: {len(player_histories)}\n"
    stats_text += f"Showing: {len(players_to_plot)} longest-lived players\n"
    stats_text += f"○ = Arrival, ✕ = Departure"
    
    ax.text(0.02, 0.98, stats_text,
           transform=ax.transAxes,
           fontsize=11,
           verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('player_bids_detailed.png', dpi=150, bbox_inches='tight')
    print("📊 Detailed player bids plot saved as 'player_bids_detailed.png'")
    plt.show()


if __name__ == "__main__":
    results = run_dynamic_simulation(
        total_resources=100.0,
        arrival_rate=0.5,
        departure_rate=0.2,
        num_initial_players=5,
        simulation_time=100.0,
        bidding_interval=1.0,
        alpha=1,
        seed=42
    )
    
    print("\n" + "="*70)
    print("Creating enhanced visualizations...")
    print("="*70)
    
    plot_dynamic_results(results)
    plot_player_bids_detailed(results, max_players_to_show=15)
    
    print("\n" + "="*70)
    print("✅ DYNAMIC SIMULATION COMPLETE!")
    print(f"✅ Project completed by Azeddine Belilita - 2025-11-12")
    print("="*70)