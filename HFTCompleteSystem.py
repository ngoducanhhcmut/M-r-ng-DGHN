"""
HFT OPTIMAL LIQUIDATION - COMPLETE PRODUCTION SYSTEM
====================================================

Structure:
├── hft_system.py          <- Core system (THIS FILE - RUN THIS)
├── run_experiments.py     <- Run all 4 experiments
└── results/               <- Output folder

Usage:
    python hft_system.py            # Run quick test
    python run_experiments.py       # Run full experiments (30 min)

References:
- Cartea, Jaimungal, Penalva: Algorithmic and High-Frequency Trading
- Donadio et al.: Developing High-Frequency Trading Systems
- Gregoriou: The Handbook of High Frequency Trading
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from collections import deque, defaultdict
from enum import Enum
import time
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# PART 1: DATA STRUCTURES
# ============================================================================

class OrderSide(Enum):
    BUY = 1
    SELL = -1

class OrderType(Enum):
    MARKET = 1
    LIMIT = 2

class EventType(Enum):
    ADD = 1
    CANCEL = 2
    TRADE = 3

@dataclass
class TickEvent:
    """Market data tick event"""
    timestamp: float
    event_type: EventType
    side: str  # 'bid' or 'ask'
    price: float
    size: int
    order_id: int = 0

@dataclass
class Order:
    """Trading order"""
    order_id: int
    timestamp: float
    side: OrderSide
    order_type: OrderType
    size: int
    price: Optional[float] = None
    filled: int = 0
    status: str = 'pending'
    
@dataclass
class Fill:
    """Fill event"""
    order_id: int
    timestamp: float
    price: float
    size: int

@dataclass
class PerformanceMetrics:
    """Performance metrics container"""
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    latency_max: float = 0.0
    implementation_shortfall_bps: float = 0.0
    fill_rate: float = 0.0
    final_inventory: int = 0
    total_fills: int = 0
    total_orders: int = 0
    pnl: float = 0.0
    throughput_msgs_per_sec: float = 0.0

# ============================================================================
# PART 2: SYNTHETIC DATA GENERATOR
# ============================================================================

class SyntheticLOBGenerator:
    """
    Generate realistic synthetic Limit Order Book data
    Based on: Cont, Stoikov, Talreja (2010) - A Stochastic Model for Order Book Dynamics
    """
    
    def __init__(self, base_price: float = 100.0, tick_size: float = 0.01,
                 spread: float = 0.05, volatility: float = 0.02):
        self.base_price = base_price
        self.tick_size = tick_size
        self.spread = spread
        self.volatility = volatility
        self.current_price = base_price
        
    def generate(self, n_events: int, T: float, 
                 cancel_rate: float = 0.3) -> List[TickEvent]:
        """
        Generate n_events over time horizon T
        
        Args:
            n_events: Number of events to generate
            T: Time horizon in seconds
            cancel_rate: Probability of order being cancelled (0.3 = normal, 0.6 = fleeting)
        """
        events = []
        dt = T / n_events
        current_time = 0.0
        order_id_counter = 1
        
        # Track active orders for cancellation
        active_orders = {'bid': {}, 'ask': {}}  # order_id -> (price, size, time)
        
        for i in range(n_events):
            # Price random walk
            self.current_price += np.random.normal(0, self.volatility * np.sqrt(dt))
            
            # Event type probabilities
            event_probs = np.random.random()
            
            if event_probs < 0.4:  # 40% add orders
                side = 'bid' if np.random.random() < 0.5 else 'ask'
                
                # Price relative to mid
                if side == 'bid':
                    price = self.current_price - np.random.exponential(self.spread)
                else:
                    price = self.current_price + np.random.exponential(self.spread)
                
                price = round(price / self.tick_size) * self.tick_size
                size = np.random.randint(100, 1000)
                
                events.append(TickEvent(
                    timestamp=current_time,
                    event_type=EventType.ADD,
                    side=side,
                    price=price,
                    size=size,
                    order_id=order_id_counter
                ))
                
                active_orders[side][order_id_counter] = (price, size, current_time)
                order_id_counter += 1
                
            elif event_probs < 0.4 + cancel_rate * 0.5:  # Cancel orders
                side = 'bid' if np.random.random() < 0.5 else 'ask'
                
                if active_orders[side]:
                    # Cancel random order, prefer recent ones (fleeting behavior)
                    weights = [1.0 / (current_time - t + 0.1) 
                              for oid, (p, s, t) in active_orders[side].items()]
                    weights = np.array(weights) / sum(weights)
                    
                    order_ids = list(active_orders[side].keys())
                    cancel_oid = np.random.choice(order_ids, p=weights)
                    price, size, _ = active_orders[side][cancel_oid]
                    
                    events.append(TickEvent(
                        timestamp=current_time,
                        event_type=EventType.CANCEL,
                        side=side,
                        price=price,
                        size=size,
                        order_id=cancel_oid
                    ))
                    
                    del active_orders[side][cancel_oid]
            
            else:  # 10-20% trades
                side = 'bid' if np.random.random() < 0.5 else 'ask'
                price = self.current_price + (0.5 * self.spread if side == 'ask' else -0.5 * self.spread)
                price = round(price / self.tick_size) * self.tick_size
                size = np.random.randint(50, 500)
                
                events.append(TickEvent(
                    timestamp=current_time,
                    event_type=EventType.TRADE,
                    side=side,
                    price=price,
                    size=size
                ))
            
            current_time += dt
        
        return sorted(events, key=lambda x: x.timestamp)

# ============================================================================
# PART 3: LIMIT ORDER BOOK
# ============================================================================

class LimitOrderBook:
    """Fast limit order book implementation"""
    
    def __init__(self):
        self.bids = defaultdict(int)  # price -> total size
        self.asks = defaultdict(int)
        self.bid_orders = defaultdict(dict)  # price -> {order_id: size}
        self.ask_orders = defaultdict(dict)
        self.last_trade_price = None
        self.last_update_time = 0.0
        
        # Cache for performance
        self._best_bid = None
        self._best_ask = None
        self._cache_valid = False
        
    def update(self, event: TickEvent):
        """Process event and update book"""
        self.last_update_time = event.timestamp
        self._cache_valid = False
        
        if event.event_type == EventType.ADD:
            if event.side == 'bid':
                self.bids[event.price] += event.size
                self.bid_orders[event.price][event.order_id] = event.size
            else:
                self.asks[event.price] += event.size
                self.ask_orders[event.price][event.order_id] = event.size
                
        elif event.event_type == EventType.CANCEL:
            if event.side == 'bid':
                if event.order_id in self.bid_orders.get(event.price, {}):
                    size = self.bid_orders[event.price][event.order_id]
                    self.bids[event.price] -= size
                    del self.bid_orders[event.price][event.order_id]
                    if self.bids[event.price] <= 0:
                        del self.bids[event.price]
            else:
                if event.order_id in self.ask_orders.get(event.price, {}):
                    size = self.ask_orders[event.price][event.order_id]
                    self.asks[event.price] -= size
                    del self.ask_orders[event.price][event.order_id]
                    if self.asks[event.price] <= 0:
                        del self.asks[event.price]
                        
        elif event.event_type == EventType.TRADE:
            self.last_trade_price = event.price
    
    def get_best_bid(self) -> Optional[float]:
        if not self._cache_valid:
            self._update_cache()
        return self._best_bid
    
    def get_best_ask(self) -> Optional[float]:
        if not self._cache_valid:
            self._update_cache()
        return self._best_ask
    
    def _update_cache(self):
        self._best_bid = max(self.bids.keys()) if self.bids else None
        self._best_ask = min(self.asks.keys()) if self.asks else None
        self._cache_valid = True
    
    def get_mid_price(self) -> float:
        bid = self.get_best_bid()
        ask = self.get_best_ask()
        if bid and ask:
            return (bid + ask) / 2.0
        return self.last_trade_price or 100.0
    
    def get_spread(self) -> float:
        bid = self.get_best_bid()
        ask = self.get_best_ask()
        if bid and ask:
            return ask - bid
        return 0.05
    
    def get_imbalance(self, depth: int = 5) -> float:
        """Order book imbalance (bid volume / total volume)"""
        bid_vol = sum(size for price, size in sorted(self.bids.items(), reverse=True)[:depth])
        ask_vol = sum(size for price, size in sorted(self.asks.items())[:depth])
        total = bid_vol + ask_vol
        return bid_vol / total if total > 0 else 0.5

# ============================================================================
# PART 4: OPTIMAL LIQUIDATION STRATEGY
# ============================================================================

class OptimalLiquidationStrategy:
    """
    Almgren-Chriss / Cartea-Jaimungal Optimal Liquidation
    
    Reference: Cartea, Jaimungal, Penalva - "Algorithmic and High-Frequency Trading"
    Chapter 4: Optimal Execution Strategies
    
    Model:
        dS_t = -b*nu_t dt + sigma*dW_t    (permanent impact)
        S^exec_t = S_t - k*nu_t            (temporary impact)
        
    Objective:
        max E[X_T + Q_T*S_T - alpha*Q_T^2 - phi*integral(Q_t^2 dt)]
    
    Solution: Exponential trajectory Q_t* = Q_0 * exp(-lambda*t)
    """
    
    def __init__(self, Q0: int, T: float, sigma: float,
                 phi: float, alpha: float, k: float, b: float):
        self.Q0 = Q0
        self.T = T
        self.sigma = sigma
        self.phi = phi
        self.alpha = alpha
        self.k = k
        self.b = b
        
        # Compute trajectory parameters (Cartea eq. 4.15-4.18)
        self.kappa = np.sqrt(2 * phi / k) if k > 0 else 0.1
        self.lambda_ = self.kappa * (1 + alpha * self.kappa / (2 * phi))
        
        # Pre-compute trajectory table for fast lookup
        self.trajectory_table = self._build_trajectory_table()
    
    def _build_trajectory_table(self, n_points: int = 1000) -> Dict:
        """Pre-compute optimal trajectory for performance"""
        table = {}
        for i in range(n_points + 1):
            t = (i / n_points) * self.T
            Q_opt = self.Q0 * np.exp(-self.lambda_ * t)
            nu_opt = self.lambda_ * Q_opt
            table[t] = (Q_opt, nu_opt)
        return table
    
    def get_optimal_inventory(self, t: float) -> float:
        """Q_t* = Q_0 * exp(-lambda * t)"""
        if t >= self.T:
            return 0.0
        return self.Q0 * np.exp(-self.lambda_ * t)
    
    def get_optimal_rate(self, t: float, Q_current: float) -> float:
        """
        Optimal trading rate with feedback control
        
        Returns: shares per second
        """
        if t >= self.T:
            return Q_current / 0.01  # Emergency liquidation
        
        Q_target = self.get_optimal_inventory(t)
        time_remaining = max(self.T - t, 0.01)
        
        # Target rate from trajectory
        nu_target = self.lambda_ * Q_target
        
        # Feedback term (proportional control)
        error = Q_current - Q_target
        feedback_gain = 3.0
        nu_feedback = feedback_gain * error / time_remaining
        
        nu_total = nu_target + nu_feedback
        return max(0, min(nu_total, Q_current / 0.1))  # Clamp
    
    def decide_order_type(self, nu_t: float, imbalance: float, 
                         time_remaining: float) -> OrderType:
        """Decide market vs limit based on urgency and book state"""
        urgency = nu_t / (self.Q0 / self.T)  # Relative to TWAP
        time_pressure = time_remaining < 0.1 * self.T
        adverse_book = imbalance < 0.45  # Weak bids for selling
        
        # Use market if: urgent OR time pressure OR adverse book
        if urgency > 2.0 or time_pressure or adverse_book:
            return OrderType.MARKET
        return OrderType.LIMIT

# ============================================================================
# PART 5: ORDER MANAGEMENT SYSTEM
# ============================================================================

class OrderManagementSystem:
    """Manages orders, fills, inventory, and P&L"""
    
    def __init__(self, initial_inventory: int, initial_price: float):
        self.inventory = initial_inventory
        self.cash = 0.0
        self.initial_inventory = initial_inventory
        self.initial_price = initial_price
        self.benchmark_value = initial_inventory * initial_price
        
        self.orders: List[Order] = []
        self.fills: List[Fill] = []
        self.next_order_id = 1
    
    def create_order(self, timestamp: float, side: OrderSide,
                    order_type: OrderType, size: int,
                    price: Optional[float] = None) -> Order:
        order = Order(
            order_id=self.next_order_id,
            timestamp=timestamp,
            side=side,
            order_type=order_type,
            size=size,
            price=price
        )
        self.orders.append(order)
        self.next_order_id += 1
        return order
    
    def process_fill(self, fill: Fill):
        self.fills.append(fill)
        
        order = next((o for o in self.orders if o.order_id == fill.order_id), None)
        if order:
            order.filled += fill.size
            if order.filled >= order.size:
                order.status = 'filled'
            
            if order.side == OrderSide.SELL:
                self.inventory -= fill.size
                self.cash += fill.price * fill.size
            else:
                self.inventory += fill.size
                self.cash -= fill.price * fill.size
    
    def get_pnl(self, current_price: float) -> float:
        """Total P&L"""
        return self.cash + self.inventory * current_price
    
    def get_implementation_shortfall_bps(self, current_price: float) -> float:
        """
        Implementation Shortfall in basis points
        IS = (Benchmark - Actual) / Benchmark * 10000
        """
        actual_value = self.cash + self.inventory * current_price
        shortfall = self.benchmark_value - actual_value
        return (shortfall / self.benchmark_value) * 10000 if self.benchmark_value > 0 else 0

# ============================================================================
# PART 6: EXCHANGE SIMULATOR
# ============================================================================

class ExchangeSimulator:
    """Simulates matching engine with market impact"""
    
    def __init__(self, book: LimitOrderBook, latency_us: float = 0.0):
        self.book = book
        self.latency_us = latency_us
    
    def match_order(self, order: Order, timestamp: float) -> List[Fill]:
        """Simulate order matching"""
        fills = []
        execution_time = timestamp + self.latency_us / 1e6
        
        if order.order_type == OrderType.MARKET:
            # Market order: immediate fill with impact
            if order.side == OrderSide.SELL:
                bid = self.book.get_best_bid()
                if bid:
                    impact = self._calculate_temporary_impact(order.size)
                    fill_price = bid - impact
                    fills.append(Fill(order.order_id, execution_time, fill_price, order.size))
                    
        elif order.order_type == OrderType.LIMIT:
            # Limit order: probabilistic fill
            if order.side == OrderSide.SELL and order.price:
                ask = self.book.get_best_ask()
                
                # Aggressive limit (at or better than best ask)
                if ask and order.price <= ask:
                    fill_prob = 0.8
                else:
                    fill_prob = 0.4  # Passive limit
                
                if np.random.random() < fill_prob:
                    fills.append(Fill(order.order_id, execution_time, order.price, order.size))
        
        return fills
    
    def _calculate_temporary_impact(self, size: int) -> float:
        """Market impact model: sqrt function"""
        return 0.005 * np.sqrt(size / 100.0)  # 0.5% for 100 shares

# ============================================================================
# PART 7: SIMULATION ENGINE
# ============================================================================

class HFTSimulation:
    """Main simulation orchestrator with metrics collection"""
    
    def __init__(self, strategy: OptimalLiquidationStrategy, 
                 latency_us: float = 0.0, name: str = "Simulation"):
        self.strategy = strategy
        self.book = LimitOrderBook()
        self.oms = OrderManagementSystem(strategy.Q0, 100.0)
        self.exchange = ExchangeSimulator(self.book, latency_us)
        self.name = name
        
        # Metrics
        self.latencies_us = []
        self.timestamps = []
        self.inventories = []
        self.pnls = []
        self.mid_prices = []
        
    def run(self, events: List[TickEvent], decision_interval_s: float = 1.0):
        """Run simulation"""
        start_time = events[0].timestamp
        last_decision_time = start_time
        n_events = 0
        
        for event in events:
            t_start = time.perf_counter()
            
            # Update book
            self.book.update(event)
            n_events += 1
            
            # Trading decision at intervals
            elapsed = event.timestamp - start_time
            if event.timestamp - last_decision_time >= decision_interval_s:
                self._make_decision(elapsed, event.timestamp)
                last_decision_time = event.timestamp
                
                # Measure latency
                latency_us = (time.perf_counter() - t_start) * 1e6
                self.latencies_us.append(latency_us)
            
            # Record metrics
            if n_events % 100 == 0:  # Sample every 100 events
                self.timestamps.append(elapsed)
                self.inventories.append(self.oms.inventory)
                mid = self.book.get_mid_price()
                self.mid_prices.append(mid)
                self.pnls.append(self.oms.get_pnl(mid))
        
        # Final metrics
        return self.compute_metrics()
    
    def _make_decision(self, t: float, timestamp: float):
        """Make trading decision"""
        Q = self.oms.inventory
        if Q <= 0:
            return
        
        # Get optimal rate
        nu_t = self.strategy.get_optimal_rate(t, Q)
        if nu_t < 1:
            return
        
        # Decide order type
        imbalance = self.book.get_imbalance()
        time_remaining = self.strategy.T - t
        order_type = self.strategy.decide_order_type(nu_t, imbalance, time_remaining)
        
        # Create order
        size = min(int(nu_t * 1.0), Q)  # 1 second worth
        price = self.book.get_best_bid() if order_type == OrderType.LIMIT else None
        
        order = self.oms.create_order(timestamp, OrderSide.SELL, order_type, size, price)
        
        # Match
        fills = self.exchange.match_order(order, timestamp)
        for fill in fills:
            self.oms.process_fill(fill)
    
    def compute_metrics(self) -> PerformanceMetrics:
        """Compute final metrics"""
        latencies = np.array(self.latencies_us) if self.latencies_us else np.array([0])
        mid = self.book.get_mid_price()
        
        return PerformanceMetrics(
            latency_p50=np.percentile(latencies, 50),
            latency_p95=np.percentile(latencies, 95),
            latency_p99=np.percentile(latencies, 99),
            latency_max=np.max(latencies),
            implementation_shortfall_bps=self.oms.get_implementation_shortfall_bps(mid),
            fill_rate=len(self.oms.fills) / len(self.oms.orders) if self.oms.orders else 0,
            final_inventory=self.oms.inventory,
            total_fills=len(self.oms.fills),
            total_orders=len(self.oms.orders),
            pnl=self.oms.get_pnl(mid)
        )

# ============================================================================
# PART 8: EXPERIMENTS
# ============================================================================

class ExperimentRunner:
    """Run all required experiments"""
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Default parameters
        self.Q0 = 10000
        self.T = 600.0
        self.sigma = 0.02
        self.k = 1e-6
        self.b = 1e-7
        
    def run_experiment_A(self, n_runs: int = 30):
        """Experiment A: Baseline performance"""
        print("\n" + "="*70)
        print("EXPERIMENT A: BASELINE PERFORMANCE")
        print("="*70)
        
        phi = 1e-7
        alpha = 1e-6
        results = []
        
        for run in range(n_runs):
            print(f"Run {run+1}/{n_runs}...", end='\r')
            
            # Generate data
            generator = SyntheticLOBGenerator()
            events = generator.generate(n_events=50000, T=self.T, cancel_rate=0.3)
            
            # Run simulation
            strategy = OptimalLiquidationStrategy(self.Q0, self.T, self.sigma, 
                                                 phi, alpha, self.k, self.b)
            sim = HFTSimulation(strategy, latency_us=100, name=f"Baseline-{run}")
            metrics = sim.run(events)
            
            results.append({
                'run': run,
                'latency_p50': metrics.latency_p50,
                'latency_p95': metrics.latency_p95,
                'latency_p99': metrics.latency_p99,
                'IS_bps': metrics.implementation_shortfall_bps,
                'fill_rate': metrics.fill_rate,
                'final_inventory': metrics.final_inventory
            })
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / "exp_a_baseline.csv", index=False)
        
        print(f"\nResults (N={n_runs}):")
        print(df.describe())
        return df
    
    def run_experiment_B(self, n_runs: int = 10):
        """Experiment B: Latency impact"""
        print("\n" + "="*70)
        print("EXPERIMENT B: LATENCY IMPACT STUDY")
        print("="*70)
        
        phi = 1e-7
        alpha = 1e-6
        latencies_us = [0, 100, 1000, 10000, 100000]  # 0, 100µs, 1ms, 10ms, 100ms
        results = []
        
        for latency in latencies_us:
            print(f"\nTesting latency: {latency}µs")
            
            for run in range(n_runs):
                print(f"  Run {run+1}/{n_runs}...", end='\r')
                
                generator = SyntheticLOBGenerator()
                events = generator.generate(n_events=30000, T=self.T, cancel_rate=0.3)
                
                strategy = OptimalLiquidationStrategy(self.Q0, self.T, self.sigma, 
                                                     phi, alpha, self.k, self.b)
                sim = HFTSimulation(strategy, latency_us=latency)
                metrics = sim.run(events)
                
                results.append({
                    'latency_us': latency,
                    'latency_ms': latency / 1000,
                    'run': run,
                    'IS_bps': metrics.implementation_shortfall_bps,
                    'fill_rate': metrics.fill_rate,
                    'pnl': metrics.pnl
                })
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / "exp_b_latency.csv", index=False)
        
        # Summary
        summary = df.groupby('latency_ms').agg({
            'IS_bps': ['mean', 'std'],
            'pnl': ['mean', 'std']
        }).round(2)
        print("\n" + str(summary))
        
        return df
    
    def run_experiment_C(self, n_runs: int = 10):
        """Experiment C: Trade-off sweep (efficient frontier)"""
        print("\n" + "="*70)
        print("EXPERIMENT C: TRADE-OFF ANALYSIS")
        print("="*70)
        
        phi_values = [1e-8, 1e-7, 1e-6, 1e-5]
        alpha_values = [0, 1e-6, 1e-5]
        results = []
        
        for phi in phi_values:
            for alpha in alpha_values:
                print(f"\nTesting φ={phi:.1e}, α={alpha:.1e}")
                
                for run in range(n_runs):
                    print(f"  Run {run+1}/{n_runs}...", end='\r')
                    
                    generator = SyntheticLOBGenerator()
                    events = generator.generate(n_events=30000, T=self.T, cancel_rate=0.3)
                    
                    strategy = OptimalLiquidationStrategy(self.Q0, self.T, self.sigma,
                                                         phi, alpha, self.k, self.b)
                    sim = HFTSimulation(strategy, latency_us=100)
                    metrics = sim.run(events)
                    
                    results.append({
                        'phi': phi,
                        'alpha': alpha,
                        'run': run,
                        'IS_bps': metrics.implementation_shortfall_bps,
                        'final_inventory': metrics.final_inventory,
                        'pnl': metrics.pnl
                    })
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / "exp_c_tradeoff.csv", index=False)
        
        # Summary
        summary = df.groupby(['phi', 'alpha']).agg({
            'IS_bps': ['mean', 'std'],
            'final_inventory': 'mean',
            'pnl': ['mean', 'std']
        }).round(2)
        print("\n" + str(summary))
        
        return df
    
    def run_experiment_D(self, n_runs: int = 15):
        """Experiment D: Fleeting orders stress test"""
        print("\n" + "="*70)
        print("EXPERIMENT D: FLEETING ORDERS STRESS TEST")
        print("="*70)
        
        phi = 1e-7
        alpha = 1e-6
        cancel_rates = [0.3, 0.6]  # Normal vs fleeting
        results = []
        
        for cancel_rate in cancel_rates:
            market_type = "Normal" if cancel_rate == 0.3 else "Fleeting"
            print(f"\nTesting {market_type} market (cancel rate: {cancel_rate:.0%})")
            
            for run in range(n_runs):
                print(f"  Run {run+1}/{n_runs}...", end='\r')
                
                generator = SyntheticLOBGenerator()
                events = generator.generate(n_events=30000, T=self.T, 
                                           cancel_rate=cancel_rate)
                
                strategy = OptimalLiquidationStrategy(self.Q0, self.T, self.sigma,
                                                     phi, alpha, self.k, self.b)
                sim = HFTSimulation(strategy, latency_us=100)
                metrics = sim.run(events)
                
                results.append({
                    'cancel_rate': cancel_rate,
                    'market_type': market_type,
                    'run': run,
                    'IS_bps': metrics.implementation_shortfall_bps,
                    'fill_rate': metrics.fill_rate,
                    'final_inventory': metrics.final_inventory
                })
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / "exp_d_fleeting.csv", index=False)
        
        # Summary
        summary = df.groupby('market_type').agg({
            'IS_bps': ['mean', 'std'],
            'fill_rate': ['mean', 'std']
        }).round(2)
        print("\n" + str(summary))
        
        return df
    
    def generate_visualizations(self):
        """Generate all plots"""
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)
        
        # Plot 1: Latency impact
        try:
            df_b = pd.read_csv(self.output_dir / "exp_b_latency.csv")
            summary = df_b.groupby('latency_ms')['IS_bps'].agg(['mean', 'std'])
            
            plt.figure(figsize=(10, 6))
            plt.errorbar(summary.index, summary['mean'], yerr=summary['std'], 
                        marker='o', capsize=5, linewidth=2)
            plt.xlabel('Latency (ms)', fontsize=12)
            plt.ylabel('Implementation Shortfall (bps)', fontsize=12)
            plt.title('Impact of Latency on Execution Cost', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.output_dir / "latency_impact.png", dpi=300)
            print("✓ Saved: latency_impact.png")
            plt.close()
        except Exception as e:
            print(f"✗ Could not plot latency impact: {e}")
        
        # Plot 2: Efficient frontier
        try:
            df_c = pd.read_csv(self.output_dir / "exp_c_tradeoff.csv")
            summary = df_c.groupby(['phi', 'alpha']).agg({
                'IS_bps': ['mean', 'std'],
                'pnl': ['mean', 'std']
            })
            
            plt.figure(figsize=(10, 6))
            for alpha in df_c['alpha'].unique():
                data = summary.loc[(slice(None), alpha), :]
                plt.errorbar(data[('IS_bps', 'mean')], 
                           data[('pnl', 'mean')],
                           xerr=data[('IS_bps', 'std')],
                           yerr=data[('pnl', 'std')],
                           marker='o', label=f'α={alpha:.1e}', capsize=5)
            
            plt.xlabel('Implementation Shortfall (bps)', fontsize=12)
            plt.ylabel('P&L', fontsize=12)
            plt.title('Efficient Frontier: Risk-Return Trade-off', fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.output_dir / "efficient_frontier.png", dpi=300)
            print("✓ Saved: efficient_frontier.png")
            plt.close()
        except Exception as e:
            print(f"✗ Could not plot efficient frontier: {e}")
        
        # Plot 3: Fleeting orders comparison
        try:
            df_d = pd.read_csv(self.output_dir / "exp_d_fleeting.csv")
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # IS comparison
            df_d.boxplot(column='IS_bps', by='market_type', ax=axes[0])
            axes[0].set_title('Implementation Shortfall')
            axes[0].set_xlabel('Market Type')
            axes[0].set_ylabel('IS (bps)')
            
            # Fill rate comparison
            df_d.boxplot(column='fill_rate', by='market_type', ax=axes[1])
            axes[1].set_title('Fill Rate')
            axes[1].set_xlabel('Market Type')
            axes[1].set_ylabel('Fill Rate')
            
            plt.suptitle('Impact of Fleeting Orders', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(self.output_dir / "fleeting_orders.png", dpi=300)
            print("✓ Saved: fleeting_orders.png")
            plt.close()
        except Exception as e:
            print(f"✗ Could not plot fleeting orders: {e}")
    
    def generate_summary_report(self):
        """Generate summary metrics table"""
        print("\n" + "="*70)
        print("GENERATING SUMMARY REPORT")
        print("="*70)
        
        summary = {}
        
        # Load all results
        files = {
            'Baseline (A)': 'exp_a_baseline.csv',
            'Latency 0µs (B)': 'exp_b_latency.csv',
            'Latency 1ms (B)': 'exp_b_latency.csv',
            'φ=1e-8 (C)': 'exp_c_tradeoff.csv',
            'φ=1e-5 (C)': 'exp_c_tradeoff.csv',
            'Fleeting 60% (D)': 'exp_d_fleeting.csv'
        }
        
        rows = []
        
        # Baseline
        try:
            df = pd.read_csv(self.output_dir / "exp_a_baseline.csv")
            rows.append({
                'Experiment': 'Baseline (A)',
                'Latency p99 (µs)': f"{df['latency_p99'].mean():.0f}",
                'IS (bps)': f"{df['IS_bps'].mean():.2f} ± {df['IS_bps'].std():.2f}",
                'Fill Rate': f"{df['fill_rate'].mean():.2%}",
                'Final Q': f"{df['final_inventory'].mean():.0f}"
            })
        except:
            pass
        
        # Latency
        try:
            df = pd.read_csv(self.output_dir / "exp_b_latency.csv")
            for lat in [0, 1000]:
                subset = df[df['latency_us'] == lat]
                rows.append({
                    'Experiment': f'Latency {lat}µs (B)' if lat == 0 else 'Latency 1ms (B)',
                    'Latency p99 (µs)': str(lat),
                    'IS (bps)': f"{subset['IS_bps'].mean():.2f} ± {subset['IS_bps'].std():.2f}",
                    'Fill Rate': f"{subset['fill_rate'].mean():.2%}",
                    'Final Q': '-'
                })
        except:
            pass
        
        # Trade-off
        try:
            df = pd.read_csv(self.output_dir / "exp_c_tradeoff.csv")
            for phi in [1e-8, 1e-5]:
                subset = df[df['phi'] == phi]
                rows.append({
                    'Experiment': f'φ={phi:.1e} (C)',
                    'Latency p99 (µs)': '-',
                    'IS (bps)': f"{subset['IS_bps'].mean():.2f} ± {subset['IS_bps'].std():.2f}",
                    'Fill Rate': '-',
                    'Final Q': f"{subset['final_inventory'].mean():.0f}"
                })
        except:
            pass
        
        # Fleeting
        try:
            df = pd.read_csv(self.output_dir / "exp_d_fleeting.csv")
            subset = df[df['cancel_rate'] == 0.6]
            rows.append({
                'Experiment': 'Fleeting 60% (D)',
                'Latency p99 (µs)': '-',
                'IS (bps)': f"{subset['IS_bps'].mean():.2f} ± {subset['IS_bps'].std():.2f}",
                'Fill Rate': f"{subset['fill_rate'].mean():.2%}",
                'Final Q': f"{subset['final_inventory'].mean():.0f}"
            })
        except:
            pass
        
        summary_df = pd.DataFrame(rows)
        summary_df.to_csv(self.output_dir / "summary_table.csv", index=False)
        
        print("\n" + "="*70)
        print("SUMMARY TABLE")
        print("="*70)
        print(summary_df.to_string(index=False))
        print("\n✓ Saved: summary_table.csv")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("HFT OPTIMAL LIQUIDATION SYSTEM")
    print("Almgren-Chriss / Cartea-Jaimungal Implementation")
    print("="*70)
    
    runner = ExperimentRunner(output_dir="results")
    
    # Run all experiments
    # For QUICK TEST: Use n_runs=3 (takes ~2-3 minutes)
    # For FULL RUN: Use n_runs values in comments (takes ~20-30 minutes)
    print("\nStarting experiments... (QUICK TEST MODE: ~2-3 minutes)")
    print("For full results, change n_runs values to: A=30, B=10, C=10, D=15\n")
    
    runner.run_experiment_A(n_runs=3)   # Quick test (use 30 for full)
    runner.run_experiment_B(n_runs=2)   # Quick test (use 10 for full)
    runner.run_experiment_C(n_runs=2)   # Quick test (use 10 for full)
    runner.run_experiment_D(n_runs=2)   # Quick test (use 15 for full)
    
    # Generate visualizations
    runner.generate_visualizations()
    
    # Generate summary
    runner.generate_summary_report()
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED!")
    print("="*70)
    print(f"\nResults saved in: {runner.output_dir}/")
    print("\nFiles generated:")
    print("  - exp_a_baseline.csv")
    print("  - exp_b_latency.csv")
    print("  - exp_c_tradeoff.csv")
    print("  - exp_d_fleeting.csv")
    print("  - summary_table.csv")
    print("  - latency_impact.png")
    print("  - efficient_frontier.png")
    print("  - fleeting_orders.png")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()