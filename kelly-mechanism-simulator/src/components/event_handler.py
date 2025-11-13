"""
Simple event handler used by the dynamic demo.

This module provides a minimal Event dataclass and an EventHandler class
that implements a discrete-time simulation with arrivals, departures and
bidding rounds. It is intentionally lightweight and designed to match the
data structures expected by `dynamic_demo.py`:

- `results['events']` entries include: {'time', 'type', 'num_players', 'player_id'(optional)}
- `results['market_states']` entries include: {'time', 'total_bids', 'bids', 'allocations'}
- `results['player_counts']` entries include: {'time', 'count'}

The EventHandler uses `Player` and `KellyMechanism` from the sibling
`components` package.
"""
from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class Event:
    time: float
    event_type: str
    data: Optional[Dict[str, Any]] = None


class EventHandler:
    """Lightweight event handler compatible with `dynamic_demo.py`."""

    def __init__(
        self,
        total_resources: float = 100.0,
        arrival_rate: float = 0.5,
        departure_rate: float = 0.3,
        num_initial_players: int = 3,
        simulation_time: float = 100.0,
        bidding_interval: float = 1.0,
        alpha: float = 1.0,
        seed: Optional[int] = None,
    ):
        # Local imports to avoid top-level circular import issues
        from .player import Player
        from .kelly_mechanism import KellyMechanism
        import numpy as _np
        import random as _random

        self.Player = Player
        self.KellyMechanism = KellyMechanism
        self._np = _np
        self._random = _random

        self.total_resources = float(total_resources)
        self.arrival_rate = float(arrival_rate)
        self.departure_rate = float(departure_rate)
        self.num_initial_players = int(num_initial_players)
        self.simulation_time = float(simulation_time)
        self.bidding_interval = float(bidding_interval)
        self.alpha = float(alpha)

        if seed is not None:
            self._np.random.seed(seed)
            self._random.seed(seed)

        # Active players map: player_id -> Player instance
        self.players: Dict[int, Player] = {}
        for _ in range(self.num_initial_players):
            p = self._create_random_player()
            self.players[p.player_id] = p

        self.mechanism = self.KellyMechanism(total_resources=self.total_resources, alpha=self.alpha)

    def _create_random_player(self):
        # Sample a valuation in a reasonable range and create a Player
        valuation = float(self._np.random.uniform(50.0, 150.0))
        return self.Player(valuation=valuation, initial_bid=1.0)

    def run(self) -> Dict[str, Any]:
        """Execute the discrete-time simulation and return aggregated results."""
        events = []
        market_states = []
        player_counts = []

        t = 0.0
        # Run until simulation_time inclusive at discrete bidding intervals
        while t <= self.simulation_time + 1e-9:
            # ARRIVALS: Poisson arrivals with mean lambda*dt
            lam = self.arrival_rate * self.bidding_interval
            num_arrivals = int(self._np.random.poisson(lam)) if lam > 0 else 0
            for _ in range(num_arrivals):
                p = self._create_random_player()
                self.players[p.player_id] = p
                events.append({'time': t, 'type': 'arrival', 'num_players': len(self.players), 'player_id': p.player_id})

            # DEPARTURES: each existing player leaves with prob mu*dt
            if self.departure_rate > 0 and self.players:
                prob = min(1.0, self.departure_rate * self.bidding_interval)
                to_remove = [pid for pid, pl in list(self.players.items()) if self._random.random() < prob]
                for pid in to_remove:
                    # remove and record departure with player id
                    del self.players[pid]
                    events.append({'time': t, 'type': 'departure', 'num_players': len(self.players), 'player_id': pid})

            # Record player count snapshot
            player_counts.append({'time': t, 'count': len(self.players)})

            # BIDDING ROUND: compute bids and allocations
            bids: Dict[int, float] = {pid: float(p.current_bid) for pid, p in self.players.items()}

            # Sequential best-response updates (simple Gauss-Seidel style)
            for pid, pl in list(self.players.items()):
                s_minus_i = sum(b for i, b in bids.items() if i != pid) + 1e-9
                new_bid = pl.update_bid(s_minus_i, alpha=self.alpha, lambda_price=1.0)
                bids[pid] = float(new_bid)

            allocations = self.mechanism.allocate(bids)

            # Update player allocations/state
            for pid, pl in list(self.players.items()):
                alloc = allocations.get(pid, 0.0)
                pl.receive_allocation(resources=float(alloc), price=1.0)

            # Store market state including full bids map (required by dynamic_demo)
            market_states.append({
                'time': t,
                'total_bids': float(sum(bids.values())),
                'bids': bids.copy(),
                'allocations': allocations.copy()
            })

            t += self.bidding_interval

        return {
            'events': events,
            'market_states': market_states,
            'player_counts': player_counts
        }
