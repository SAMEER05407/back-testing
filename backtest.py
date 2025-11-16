
import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from collections import deque
import logging

# Import your bot components
from main import (
    Config, ATREngine, VWAPEngine, MarketStructureDetector,
    OrderflowEngine, ProbabilityEngine, PreSignalValidator,
    StrategyEngine, setup_logger
)

# ==================== BACKTEST CONFIGURATION ====================
class BacktestConfig:
    STARTING_CAPITAL = 15.0
    LEVERAGE = 2.0
    TP_PERCENT = 0.002  # 0.2%
    SL_PERCENT = 0.002  # 0.2%
    FEE_PERCENT = 0.0004  # 0.04% per side
    SLIPPAGE_PERCENT = 0.0001  # 0.01%
    
    START_DATE = datetime.now() - timedelta(days=30)
    END_DATE = datetime.now()
    
    PAIRS = Config.PAIRS
    COOLDOWN_MINUTES = Config.SIGNAL_COOLDOWN_MINUTES

# ==================== HISTORICAL DATA FETCHER ====================
class HistoricalDataFetcher:
    def __init__(self):
        self.logger = setup_logger('DataFetcher')
        
    async def fetch_klines(self, pair: str, start_time: datetime, end_time: datetime) -> List[dict]:
        """Fetch 1m klines from Binance Futures"""
        import ccxt
        
        exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        
        all_candles = []
        current_start = int(start_time.timestamp() * 1000)
        end_ts = int(end_time.timestamp() * 1000)
        
        self.logger.info(f"Fetching {pair} data from {start_time} to {end_time}")
        
        while current_start < end_ts:
            try:
                ohlcv = await asyncio.to_thread(
                    exchange.fetch_ohlcv,
                    pair,
                    '1m',
                    since=current_start,
                    limit=1000
                )
                
                if not ohlcv:
                    break
                
                for candle in ohlcv:
                    timestamp, open_price, high, low, close, volume = candle
                    
                    if timestamp >= end_ts:
                        break
                        
                    all_candles.append({
                        'timestamp': timestamp,
                        'open': float(open_price),
                        'high': float(high),
                        'low': float(low),
                        'close': float(close),
                        'volume': float(volume),
                        'is_closed': True,
                        'trades': 100,  # Approximation
                        'latency_ms': np.random.uniform(50, 150)  # Simulated latency
                    })
                
                if len(ohlcv) < 1000:
                    break
                    
                current_start = ohlcv[-1][0] + 60000
                await asyncio.sleep(0.1)  # Rate limiting
                
            except Exception as e:
                self.logger.error(f"Error fetching {pair}: {e}")
                await asyncio.sleep(1)
                
        self.logger.info(f"Fetched {len(all_candles)} candles for {pair}")
        return all_candles

    def simulate_orderbook(self, candle: dict) -> Dict:
        """Simulate orderbook from candle data"""
        mid_price = (candle['high'] + candle['low']) / 2
        spread = (candle['high'] - candle['low']) * 0.1  # 10% of range
        
        # Generate realistic bid/ask levels
        bids = []
        asks = []
        
        for i in range(20):
            bid_price = mid_price - spread * (i + 1) * 0.1
            ask_price = mid_price + spread * (i + 1) * 0.1
            
            # Volume decreases with distance
            volume = candle['volume'] / 20 * (1 / (i + 1))
            
            bids.append([bid_price, volume])
            asks.append([ask_price, volume])
        
        return {
            'bids': bids,
            'asks': asks,
            'timestamp': candle['timestamp'],
            'latency_ms': candle.get('latency_ms', 100)
        }

# ==================== TRADE TRACKER ====================
class Trade:
    def __init__(self, pair: str, direction: str, entry_price: float, 
                 tp_price: float, sl_price: float, size: float, 
                 confidence: float, timestamp: int, signal_data: dict):
        self.pair = pair
        self.direction = direction
        self.entry_price = entry_price
        self.tp_price = tp_price
        self.sl_price = sl_price
        self.size = size
        self.confidence = confidence
        self.entry_timestamp = timestamp
        self.exit_timestamp = None
        self.exit_price = None
        self.pnl = 0
        self.exit_reason = None
        self.signal_data = signal_data
        
    def to_dict(self) -> dict:
        return {
            'pair': self.pair,
            'direction': self.direction,
            'entry_price': self.entry_price,
            'entry_time': datetime.fromtimestamp(self.entry_timestamp / 1000).strftime('%Y-%m-%d %H:%M:%S'),
            'exit_price': self.exit_price,
            'exit_time': datetime.fromtimestamp(self.exit_timestamp / 1000).strftime('%Y-%m-%d %H:%M:%S') if self.exit_timestamp else None,
            'tp_price': self.tp_price,
            'sl_price': self.sl_price,
            'size': self.size,
            'pnl': self.pnl,
            'exit_reason': self.exit_reason,
            'confidence': self.confidence
        }

# ==================== BACKTEST ENGINE ====================
class BacktestEngine:
    def __init__(self):
        self.config = BacktestConfig()
        self.strategy = StrategyEngine(Config)
        self.data_fetcher = HistoricalDataFetcher()
        self.logger = setup_logger('BacktestEngine')
        
        # State
        self.equity = BacktestConfig.STARTING_CAPITAL
        self.equity_curve = [BacktestConfig.STARTING_CAPITAL]
        self.trades: List[Trade] = []
        self.active_trades: Dict[str, Trade] = {}
        self.last_signal_time: Dict[str, int] = {}
        self.rejected_signals: List[dict] = []
        
        # Historical data storage
        self.historical_data: Dict[str, List[dict]] = {}
        
    async def load_historical_data(self):
        """Load 1 month of historical data for all pairs"""
        self.logger.info("=" * 70)
        self.logger.info("📊 LOADING HISTORICAL DATA (1 MONTH)")
        self.logger.info("=" * 70)
        
        for pair in self.config.PAIRS:
            candles = await self.data_fetcher.fetch_klines(
                pair,
                self.config.START_DATE,
                self.config.END_DATE
            )
            self.historical_data[pair] = candles
            
        self.logger.info(f"✅ Loaded data for {len(self.config.PAIRS)} pairs")
        
    def can_trade(self, pair: str, timestamp: int) -> bool:
        """Check if we can take a new trade (cooldown)"""
        if pair in self.last_signal_time:
            cooldown_ms = self.config.COOLDOWN_MINUTES * 60 * 1000
            if timestamp - self.last_signal_time[pair] < cooldown_ms:
                return False
        return True
    
    def execute_trade(self, signal: dict, timestamp: int) -> Optional[Trade]:
        """Execute trade with slippage and fees"""
        pair = signal['pair']
        direction = signal['direction']
        entry = signal['entry']
        
        # Apply slippage
        if direction == 'LONG':
            entry_price = entry * (1 + BacktestConfig.SLIPPAGE_PERCENT)
            tp_price = entry_price * (1 + BacktestConfig.TP_PERCENT)
            sl_price = entry_price * (1 - BacktestConfig.SL_PERCENT)
        else:
            entry_price = entry * (1 - BacktestConfig.SLIPPAGE_PERCENT)
            tp_price = entry_price * (1 - BacktestConfig.TP_PERCENT)
            sl_price = entry_price * (1 + BacktestConfig.SL_PERCENT)
        
        # Calculate position size
        position_value = self.equity * BacktestConfig.LEVERAGE
        
        # Entry fee
        entry_fee = position_value * BacktestConfig.FEE_PERCENT
        self.equity -= entry_fee
        
        trade = Trade(
            pair=pair,
            direction=direction,
            entry_price=entry_price,
            tp_price=tp_price,
            sl_price=sl_price,
            size=position_value,
            confidence=signal['confidence_probability'],
            timestamp=timestamp,
            signal_data=signal
        )
        
        self.active_trades[pair] = trade
        self.last_signal_time[pair] = timestamp
        
        self.logger.debug(f"{pair}: Opened {direction} @ {entry_price:.4f} (TP: {tp_price:.4f}, SL: {sl_price:.4f})")
        
        return trade
    
    def check_exit(self, trade: Trade, candle: dict) -> Optional[str]:
        """Check if TP or SL hit"""
        high = candle['high']
        low = candle['low']
        
        if trade.direction == 'LONG':
            if high >= trade.tp_price:
                return 'TP'
            elif low <= trade.sl_price:
                return 'SL'
        else:
            if low <= trade.tp_price:
                return 'TP'
            elif high >= trade.sl_price:
                return 'SL'
        
        return None
    
    def close_trade(self, trade: Trade, exit_price: float, exit_reason: str, timestamp: int):
        """Close trade and calculate PnL"""
        # Apply slippage on exit
        if trade.direction == 'LONG':
            exit_price = exit_price * (1 - BacktestConfig.SLIPPAGE_PERCENT)
        else:
            exit_price = exit_price * (1 + BacktestConfig.SLIPPAGE_PERCENT)
        
        # Calculate PnL
        if trade.direction == 'LONG':
            price_change = (exit_price - trade.entry_price) / trade.entry_price
        else:
            price_change = (trade.entry_price - exit_price) / trade.entry_price
        
        gross_pnl = trade.size * price_change
        
        # Exit fee
        exit_fee = trade.size * BacktestConfig.FEE_PERCENT
        
        net_pnl = gross_pnl - exit_fee
        
        trade.exit_price = exit_price
        trade.exit_timestamp = timestamp
        trade.exit_reason = exit_reason
        trade.pnl = net_pnl
        
        self.equity += net_pnl
        self.equity_curve.append(self.equity)
        self.trades.append(trade)
        
        del self.active_trades[trade.pair]
        
        self.logger.debug(f"{trade.pair}: Closed {trade.direction} @ {exit_price:.4f} ({exit_reason}) | PnL: ${net_pnl:.2f}")
    
    async def run_backtest(self):
        """Main backtest loop"""
        self.logger.info("=" * 70)
        self.logger.info("🚀 STARTING BACKTEST")
        self.logger.info("=" * 70)
        self.logger.info(f"Capital: ${self.config.STARTING_CAPITAL}")
        self.logger.info(f"Leverage: {self.config.LEVERAGE}x")
        self.logger.info(f"TP/SL: {self.config.TP_PERCENT * 100}%")
        self.logger.info(f"Fees: {self.config.FEE_PERCENT * 100}% per side")
        self.logger.info("=" * 70)
        
        # Get all timestamps (synchronized across pairs)
        all_timestamps = set()
        for pair, candles in self.historical_data.items():
            for candle in candles:
                all_timestamps.add(candle['timestamp'])
        
        sorted_timestamps = sorted(list(all_timestamps))
        
        total_candles = len(sorted_timestamps)
        progress_interval = total_candles // 20
        
        for idx, timestamp in enumerate(sorted_timestamps):
            # Progress indicator
            if idx % progress_interval == 0:
                progress = (idx / total_candles) * 100
                self.logger.info(f"Progress: {progress:.1f}% ({idx}/{total_candles})")
            
            # Process each pair
            for pair in self.config.PAIRS:
                # Find candle for this timestamp
                pair_candles = self.historical_data[pair]
                current_candle = None
                
                for candle in pair_candles:
                    if candle['timestamp'] == timestamp:
                        current_candle = candle
                        break
                
                if not current_candle:
                    continue
                
                # Check if active trade needs closing
                if pair in self.active_trades:
                    trade = self.active_trades[pair]
                    exit_reason = self.check_exit(trade, current_candle)
                    
                    if exit_reason:
                        exit_price = trade.tp_price if exit_reason == 'TP' else trade.sl_price
                        self.close_trade(trade, exit_price, exit_reason, timestamp)
                
                # Only check for new signals if no active trade
                if pair not in self.active_trades:
                    # Get historical window for analysis
                    candle_idx = pair_candles.index(current_candle)
                    lookback = min(100, candle_idx)
                    
                    if lookback < 50:
                        continue
                    
                    historical_window = pair_candles[candle_idx - lookback:candle_idx + 1]
                    
                    # Simulate orderbook
                    orderbook = self.data_fetcher.simulate_orderbook(current_candle)
                    
                    # Run strategy
                    try:
                        signal = self.strategy.analyze(pair, historical_window, orderbook)
                        
                        if signal:
                            if self.can_trade(pair, timestamp):
                                self.execute_trade(signal, timestamp)
                            else:
                                self.rejected_signals.append({
                                    'pair': pair,
                                    'timestamp': timestamp,
                                    'reason': 'Cooldown active',
                                    'signal': signal
                                })
                        
                    except Exception as e:
                        self.logger.error(f"Error analyzing {pair}: {e}")
        
        # Close any remaining open trades
        for pair, trade in list(self.active_trades.items()):
            last_candle = self.historical_data[pair][-1]
            self.close_trade(trade, last_candle['close'], 'FORCED_CLOSE', last_candle['timestamp'])
        
        self.logger.info("✅ Backtest completed")
    
    def generate_report(self) -> dict:
        """Generate comprehensive backtest report"""
        if not self.trades:
            return {'error': 'No trades executed'}
        
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl <= 0]
        
        total_trades = len(self.trades)
        wins = len(winning_trades)
        losses = len(losing_trades)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
        
        total_pnl = sum(t.pnl for t in self.trades)
        avg_pnl = total_pnl / total_trades if total_trades > 0 else 0
        
        gross_profit = sum(t.pnl for t in winning_trades)
        gross_loss = abs(sum(t.pnl for t in losing_trades))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')
        
        max_drawdown = self._calculate_max_drawdown()
        sharpe_ratio = self._calculate_sharpe_ratio()
        
        best_trade = max(self.trades, key=lambda t: t.pnl)
        worst_trade = min(self.trades, key=lambda t: t.pnl)
        
        # Daily breakdown
        daily_stats = self._calculate_daily_stats()
        
        # Per-pair stats
        pair_stats = self._calculate_pair_stats()
        
        # Rejection analysis
        rejection_stats = self._analyze_rejections()
        
        report = {
            'summary': {
                'starting_capital': BacktestConfig.STARTING_CAPITAL,
                'ending_capital': self.equity,
                'total_pnl': total_pnl,
                'roi_percent': (total_pnl / BacktestConfig.STARTING_CAPITAL) * 100,
                'total_trades': total_trades,
                'winning_trades': wins,
                'losing_trades': losses,
                'win_rate': win_rate,
                'avg_pnl_per_trade': avg_pnl,
                'profit_factor': profit_factor,
                'max_drawdown': max_drawdown,
                'sharpe_ratio': sharpe_ratio,
                'best_trade_pnl': best_trade.pnl,
                'worst_trade_pnl': worst_trade.pnl
            },
            'daily_breakdown': daily_stats,
            'pair_statistics': pair_stats,
            'rejection_analysis': rejection_stats,
            'equity_curve': self.equity_curve,
            'all_trades': [t.to_dict() for t in self.trades]
        }
        
        return report
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        peak = self.equity_curve[0]
        max_dd = 0
        
        for equity in self.equity_curve:
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak * 100
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def _calculate_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio"""
        if len(self.equity_curve) < 2:
            return 0
        
        returns = np.diff(self.equity_curve) / self.equity_curve[:-1]
        
        if len(returns) == 0 or np.std(returns) == 0:
            return 0
        
        avg_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Annualized (assuming ~500 trades/month)
        sharpe = (avg_return / std_return) * np.sqrt(500)
        
        return sharpe
    
    def _calculate_daily_stats(self) -> dict:
        """Calculate daily breakdown"""
        daily_data = {}
        
        for trade in self.trades:
            date = datetime.fromtimestamp(trade.entry_timestamp / 1000).strftime('%Y-%m-%d')
            
            if date not in daily_data:
                daily_data[date] = {
                    'signals': 0,
                    'wins': 0,
                    'losses': 0,
                    'pnl': 0
                }
            
            daily_data[date]['signals'] += 1
            if trade.pnl > 0:
                daily_data[date]['wins'] += 1
            else:
                daily_data[date]['losses'] += 1
            daily_data[date]['pnl'] += trade.pnl
        
        return daily_data
    
    def _calculate_pair_stats(self) -> dict:
        """Calculate per-pair statistics"""
        pair_data = {}
        
        for pair in self.config.PAIRS:
            pair_trades = [t for t in self.trades if t.pair == pair]
            
            if not pair_trades:
                continue
            
            wins = len([t for t in pair_trades if t.pnl > 0])
            total = len(pair_trades)
            
            pair_data[pair] = {
                'total_trades': total,
                'wins': wins,
                'losses': total - wins,
                'win_rate': (wins / total * 100) if total > 0 else 0,
                'total_pnl': sum(t.pnl for t in pair_trades),
                'avg_pnl': sum(t.pnl for t in pair_trades) / total if total > 0 else 0
            }
        
        return pair_data
    
    def _analyze_rejections(self) -> dict:
        """Analyze rejected signals"""
        rejection_reasons = {}
        
        for rejection in self.rejected_signals:
            reason = rejection['reason']
            if reason not in rejection_reasons:
                rejection_reasons[reason] = 0
            rejection_reasons[reason] += 1
        
        return {
            'total_rejected': len(self.rejected_signals),
            'reasons': rejection_reasons
        }
    
    def print_report(self, report: dict):
        """Print human-readable report"""
        print("\n" + "=" * 70)
        print("📊 BACKTEST RESULTS - 1 MONTH HISTORICAL SIMULATION")
        print("=" * 70)
        
        summary = report['summary']
        
        print(f"\n💰 FINANCIAL SUMMARY")
        print(f"Starting Capital:    ${summary['starting_capital']:.2f}")
        print(f"Ending Capital:      ${summary['ending_capital']:.2f}")
        print(f"Total P/L:           ${summary['total_pnl']:.2f}")
        print(f"ROI:                 {summary['roi_percent']:.2f}%")
        
        print(f"\n📈 TRADE STATISTICS")
        print(f"Total Trades:        {summary['total_trades']}")
        print(f"Winning Trades:      {summary['winning_trades']}")
        print(f"Losing Trades:       {summary['losing_trades']}")
        print(f"Win Rate:            {summary['win_rate']:.2f}%")
        print(f"Accuracy:            {summary['win_rate']:.2f}%")
        
        print(f"\n⚡ PERFORMANCE METRICS")
        print(f"Avg P/L per Trade:   ${summary['avg_pnl_per_trade']:.4f}")
        print(f"Profit Factor:       {summary['profit_factor']:.2f}")
        print(f"Max Drawdown:        {summary['max_drawdown']:.2f}%")
        print(f"Sharpe Ratio:        {summary['sharpe_ratio']:.2f}")
        print(f"Best Trade:          ${summary['best_trade_pnl']:.2f}")
        print(f"Worst Trade:         ${summary['worst_trade_pnl']:.2f}")
        
        print(f"\n📊 PER-PAIR BREAKDOWN")
        for pair, stats in report['pair_statistics'].items():
            print(f"\n{pair}:")
            print(f"  Trades: {stats['total_trades']}, Win Rate: {stats['win_rate']:.1f}%, P/L: ${stats['total_pnl']:.2f}")
        
        print(f"\n🚫 SIGNAL REJECTIONS")
        rejection = report['rejection_analysis']
        print(f"Total Rejected:      {rejection['total_rejected']}")
        for reason, count in rejection['reasons'].items():
            print(f"  {reason}: {count}")
        
        print("\n" + "=" * 70)
        print("📝 RECOMMENDATIONS")
        print("=" * 70)
        
        # Analysis
        win_rate = summary['win_rate']
        total_trades = summary['total_trades']
        
        if total_trades < 50:
            print("⚠️  TOO FEW SIGNALS: Bot is too strict")
            print("   → Consider lowering confidence threshold")
            print("   → Review pre-signal validation rules")
        elif win_rate < 45:
            print("⚠️  LOW WIN RATE: Filters may be too loose")
            print("   → Increase confidence threshold")
            print("   → Strengthen validation rules")
        elif win_rate > 65:
            print("✅ HIGH WIN RATE: Bot is performing well")
            print("   → Consider slightly loosening filters for more signals")
        else:
            print("✅ BALANCED PERFORMANCE")
        
        monthly_profit = summary['total_pnl']
        if monthly_profit > 0:
            print(f"\n💵 EXPECTED MONTHLY PROFIT (IF AUTOMATED): ${monthly_profit:.2f}")
            print(f"   Annualized projection: ${monthly_profit * 12:.2f}")
        
        print("=" * 70)
    
    def save_report(self, report: dict, filename: str = 'backtest_report.json'):
        """Save report to JSON"""
        with open(filename, 'w') as f:
            json.dumps(report, f, indent=2)
        self.logger.info(f"Report saved to {filename}")

# ==================== MAIN EXECUTION ====================
async def main():
    engine = BacktestEngine()
    
    # Load historical data
    await engine.load_historical_data()
    
    # Run backtest
    await engine.run_backtest()
    
    # Generate and print report
    report = engine.generate_report()
    engine.print_report(report)
    
    # Save to file
    engine.save_report(report)
    
    # Generate equity curve chart (ASCII)
    print("\n📈 EQUITY CURVE")
    print("=" * 70)
    
    equity_curve = report['equity_curve']
    if len(equity_curve) > 1:
        # Simple ASCII chart
        normalized = [(e - min(equity_curve)) / (max(equity_curve) - min(equity_curve)) * 20 for e in equity_curve]
        
        step = max(1, len(normalized) // 50)
        for i in range(0, len(normalized), step):
            bar = '█' * int(normalized[i])
            print(f"{i:4d} | {bar} ${equity_curve[i]:.2f}")
    
    print("=" * 70)

if __name__ == '__main__':
    asyncio.run(main())
