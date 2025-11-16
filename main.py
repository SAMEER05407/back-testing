
import os
import asyncio
import json
import time
import random
import websockets
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
from telegram import Bot
from telegram.error import TelegramError
import logging

# ==================== CONFIGURATION ====================
class Config:
    TELEGRAM_BOT_TOKEN: str = os.environ.get('TELEGRAM_BOT_TOKEN', '')

    PAIRS: List[str] = [
        'BTCUSDT',
        'ETHUSDT',
        'BNBUSDT',
        'SOLUSDT',
        'XRPUSDT',
        'ADAUSDT',
        'AVAXUSDT'
    ]

    BINANCE_WS_BASE: str = "wss://fstream.binance.com"

    # ATR Configuration
    ATR_PERIOD: int = 14
    ATR_TP_MULTIPLIERS: List[float] = [0.5, 1.0, 1.5]
    ATR_SL_MULTIPLIER: float = 1.0

    # VWAP Configuration
    VWAP_PERIOD: int = 100
    VWAP_STD_BANDS: List[float] = [1.0, 2.0]
    VWAP_SLOPE_THRESHOLD: float = 0.0003

    # Orderbook Configuration
    ORDERBOOK_DEPTH: int = 20

    # Market Structure Configuration
    DISPLACEMENT_THRESHOLD: float = 0.003
    NOISE_ZONE_THRESHOLD: float = 0.001
    SWING_CONFIRMATION_CANDLES: int = 3
    FVG_MIN_SIZE: float = 0.0005
    FVG_DISPLACEMENT_MIN: float = 0.002

    # Probability Model Configuration
    CONFIDENCE_THRESHOLD: float = 0.72

    # Component Weights (must sum to 1.0)
    WEIGHT_TREND: float = 0.25
    WEIGHT_VWAP: float = 0.20
    WEIGHT_ORDERFLOW: float = 0.30
    WEIGHT_STRUCTURE: float = 0.25

    # Volatility Regime Thresholds
    VOLATILITY_HIGH: float = 0.025
    VOLATILITY_NORMAL_MIN: float = 0.008
    VOLATILITY_NORMAL_MAX: float = 0.020

    # Session Configuration
    SESSION_TIMES: Dict[str, tuple] = {
        'london': (8, 16),
        'newyork': (13, 21),
        'asia': (0, 8)
    }

    SESSION_STRENGTH: Dict[str, float] = {
        'london_open': 1.2,
        'london_mid': 0.8,
        'london_close': 0.9,
        'ny_open': 1.3,
        'ny_lunch': 0.6,
        'ny_close': 1.0,
        'asia': 0.7,
        'dead_zone': 0.4
    }

    SIGNAL_COOLDOWN_MINUTES: int = 15
    MAX_CONCURRENT_PAIRS: int = 15
    RECONNECT_DELAY: int = 5
    LOG_LEVEL: str = "INFO"

    # HFT Optimizations
    LOOKBACK_CANDLES: int = 50
    HEARTBEAT_INTERVAL: int = 10
    STALE_THRESHOLD_MS: int = 2000
    MAX_LATENCY_MS: int = 650
    HIGH_LATENCY_MS: int = 800
    ORDERFLOW_DEBOUNCE_COUNT: int = 2
    DEPTH_PERSIST_MS: int = 200
    ICEBERG_CONFIRM_COUNT: int = 2
    ICEBERG_WINDOW_SEC: int = 3
    L2_REGULARIZATION: float = 0.001
    EMA_SMOOTH_PERIOD: int = 3
    MIN_WICK_BODY_RATIO: float = 2.0
    VOLATILITY_SPIKE_MULTIPLIER: float = 6.0  # Used for news candle detection in PreSignalValidator
    NEWS_CANDLE_WICK_RATIO: float = 4.0  # MODERATE STRICTNESS ADJUSTMENT: reduced from 6.0
    VOLUME_SPIKE_MULTIPLIER: float = 4.0  # MODERATE STRICTNESS ADJUSTMENT: reduced from 7.0
    MAX_ORDERBOOK_SPREAD_PCT: float = 0.15  # MODERATE STRICTNESS ADJUSTMENT: new safety check

# ==================== UTILITIES ====================
def setup_logger(name: str, level: str = Config.LOG_LEVEL):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            f'[%(asctime)s] [%(name)s] %(levelname)s: %(message)s',
            datefmt='%H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def format_price(price: float, decimals: int = 2) -> str:
    return f"{price:.{decimals}f}"

def get_session_phase() -> Tuple[str, float]:
    """Returns current session phase and strength multiplier"""
    hour = datetime.utcnow().hour
    minute = datetime.utcnow().minute
    time_decimal = hour + minute / 60.0

    if 8.0 <= time_decimal < 9.5:
        return 'london_open', Config.SESSION_STRENGTH['london_open']
    elif 9.5 <= time_decimal < 12.0:
        return 'london_mid', Config.SESSION_STRENGTH['london_mid']
    elif 12.0 <= time_decimal < 16.0:
        return 'london_close', Config.SESSION_STRENGTH['london_close']
    elif 13.0 <= time_decimal < 14.5:
        return 'ny_open', Config.SESSION_STRENGTH['ny_open']
    elif 14.5 <= time_decimal < 17.0:
        return 'ny_lunch', Config.SESSION_STRENGTH['ny_lunch']
    elif 17.0 <= time_decimal < 21.0:
        return 'ny_close', Config.SESSION_STRENGTH['ny_close']
    elif time_decimal < 8.0:
        return 'asia', Config.SESSION_STRENGTH['asia']
    else:
        return 'dead_zone', Config.SESSION_STRENGTH['dead_zone']

def ema_smooth(values: deque, period: int = 3) -> float:
    """EMA smoothing for stability"""
    if len(values) == 0:
        return 0.0
    if len(values) < period:
        return np.mean(list(values))

    vals = list(values)[-period:]
    alpha = 2 / (period + 1)
    ema = vals[0]
    for v in vals[1:]:
        ema = alpha * v + (1 - alpha) * ema
    return ema

logger = setup_logger('MainBot')

# ==================== ATR ENGINE ====================
class ATREngine:
    def __init__(self, period: int = 14, tp_multipliers: List[float] = [0.5, 1.0, 1.5], sl_multiplier: float = 1.0):
        self.period = period
        self.tp_multipliers = tp_multipliers
        self.sl_multiplier = sl_multiplier
        self.logger = setup_logger('ATREngine')
        self.volatility_history = deque(maxlen=Config.EMA_SMOOTH_PERIOD)

    def calculate(self, candles: List[dict]) -> Optional[Dict]:
        if len(candles) < self.period + 1:
            return None

        # Pre-allocate arrays for efficiency
        recent = candles[-self.period-1:]
        highs = np.array([c['high'] for c in recent], dtype=np.float64)
        lows = np.array([c['low'] for c in recent], dtype=np.float64)
        closes = np.array([c['close'] for c in recent], dtype=np.float64)

        # Vectorized TR calculation
        tr1 = highs[1:] - lows[1:]
        tr2 = np.abs(highs[1:] - closes[:-1])
        tr3 = np.abs(lows[1:] - closes[:-1])

        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = np.mean(tr)

        current_price = candles[-1]['close']
        volatility_ratio = atr / current_price if current_price > 0 else 0

        # EMA smoothing for volatility
        self.volatility_history.append(volatility_ratio)
        smoothed_volatility = ema_smooth(self.volatility_history, Config.EMA_SMOOTH_PERIOD)

        # Regime classification
        if smoothed_volatility >= Config.VOLATILITY_HIGH:
            regime = 'HIGH'
        elif smoothed_volatility >= Config.VOLATILITY_NORMAL_MAX:
            regime = 'ELEVATED'
        elif smoothed_volatility >= Config.VOLATILITY_NORMAL_MIN:
            regime = 'NORMAL'
        else:
            regime = 'LOW'

        return {
            'atr': atr,
            'volatility_ratio': smoothed_volatility,
            'regime': regime
        }

    def get_dynamic_levels(self, candles: List[dict], direction: str) -> Dict:
        atr_data = self.calculate(candles)
        if not atr_data:
            return {}

        atr = atr_data['atr']
        current_price = candles[-1]['close']

        if direction == 'LONG':
            return {
                'entry': current_price,
                'tp1': current_price + (atr * self.tp_multipliers[0]),
                'tp2': current_price + (atr * self.tp_multipliers[1]),
                'tp3': current_price + (atr * self.tp_multipliers[2]),
                'sl': current_price - (atr * self.sl_multiplier),
                'atr': atr
            }
        else:
            return {
                'entry': current_price,
                'tp1': current_price - (atr * self.tp_multipliers[0]),
                'tp2': current_price - (atr * self.tp_multipliers[1]),
                'tp3': current_price - (atr * self.tp_multipliers[2]),
                'sl': current_price + (atr * self.sl_multiplier),
                'atr': atr
            }

# ==================== INSTITUTIONAL VWAP ENGINE ====================
class VWAPEngine:
    def __init__(self, period: int = 100, std_bands: List[float] = [1.0, 2.0]):
        self.period = period
        self.std_bands = std_bands
        self.logger = setup_logger('VWAPEngine')
        self.slope_history = deque(maxlen=Config.EMA_SMOOTH_PERIOD)
        self.cached_vwap_values = deque(maxlen=20)

    def calculate(self, candles: List[dict]) -> Optional[Dict]:
        if len(candles) < self.period:
            return None

        # Dynamic window based on volatility
        volatility_ratio = self._estimate_volatility(candles[-20:])
        dynamic_period = int(self.period * (1 + volatility_ratio * 0.5))
        dynamic_period = min(dynamic_period, len(candles))

        recent = candles[-dynamic_period:]

        # Vectorized VWAP calculation
        typical_prices = np.array([(c['high'] + c['low'] + c['close']) / 3 for c in recent], dtype=np.float64)
        volumes = np.array([c['volume'] for c in recent], dtype=np.float64)

        total_volume = np.sum(volumes)
        vwap = np.sum(typical_prices * volumes) / total_volume if total_volume > 0 else 0

        # Exponential weighted std dev
        deviations = typical_prices - vwap
        weights = np.exp(-0.1 * np.arange(len(recent))[::-1])
        weighted_variance = np.sum((deviations ** 2) * volumes * weights) / np.sum(volumes * weights)
        std_dev = np.sqrt(weighted_variance) if total_volume > 0 else 0

        upper_band_1 = vwap + (std_dev * self.std_bands[0])
        lower_band_1 = vwap - (std_dev * self.std_bands[0])
        upper_band_2 = vwap + (std_dev * self.std_bands[1])
        lower_band_2 = vwap - (std_dev * self.std_bands[1])

        # EMA-smoothed slope measurement
        if len(self.cached_vwap_values) >= 5:
            vwap_array = np.array(list(self.cached_vwap_values), dtype=np.float64)
            raw_slope = np.polyfit(range(len(vwap_array)), vwap_array, 1)[0] / vwap if vwap > 0 else 0
            self.slope_history.append(raw_slope)
            slope = ema_smooth(self.slope_history, Config.EMA_SMOOTH_PERIOD)
        else:
            slope = 0

        self.cached_vwap_values.append(vwap)

        # Session-based anchored VWAP using timestamps
        anchored_vwap = self._calculate_anchored_vwap(candles)

        current_price = candles[-1]['close']
        distance = current_price - vwap
        distance_pct = (distance / vwap * 100) if vwap > 0 else 0

        # Position classification
        if current_price > upper_band_2:
            position = 'EXTREME_OVERBOUGHT'
        elif current_price > upper_band_1:
            position = 'OVERBOUGHT'
        elif current_price < lower_band_2:
            position = 'EXTREME_OVERSOLD'
        elif current_price < lower_band_1:
            position = 'OVERSOLD'
        else:
            position = 'NEUTRAL'

        slope_regime = 'TRENDING' if abs(slope) > Config.VWAP_SLOPE_THRESHOLD else 'RANGING'

        # Trend-Phase Detection
        distance_from_vwap_std = abs(distance) / std_dev if std_dev > 0 else 0
        if distance_from_vwap_std > 1.5:
            phase = 'TRENDING'
        elif lower_band_1 <= current_price <= upper_band_1 or abs(distance_from_vwap_std) <= 1.0:
            phase = 'RANGING'
        else:
            phase = 'TRANSITIONING'

        return {
            'vwap': vwap,
            'anchored_vwap': anchored_vwap,
            'upper_1': upper_band_1,
            'lower_1': lower_band_1,
            'upper_2': upper_band_2,
            'lower_2': lower_band_2,
            'std_dev': std_dev,
            'distance': distance,
            'distance_pct': distance_pct,
            'position': position,
            'slope': slope,
            'slope_regime': slope_regime,
            'phase': phase
        }

    def _estimate_volatility(self, candles: List[dict]) -> float:
        if len(candles) < 2:
            return 0.0
        prices = np.array([c['close'] for c in candles], dtype=np.float64)
        returns = np.diff(prices) / prices[:-1]
        return np.std(returns)

    def _calculate_anchored_vwap(self, candles: List[dict]) -> float:
        """Proper session-based anchored VWAP using timestamps"""
        now = datetime.utcnow()
        session_start_hour = None

        # Determine session start
        if now.hour >= 13:
            session_start_hour = 13  # NY open
        elif now.hour >= 8:
            session_start_hour = 8   # London open
        else:
            session_start_hour = 0   # Asia

        session_start = datetime(now.year, now.month, now.day, session_start_hour, 0, 0)
        session_start_ts = int(session_start.timestamp() * 1000)

        # Filter candles from session start
        session_candles = [c for c in candles if c['timestamp'] >= session_start_ts]

        if len(session_candles) < 10:
            session_candles = candles[-50:]

        # Calculate anchored VWAP
        tp = np.array([(c['high'] + c['low'] + c['close']) / 3 for c in session_candles], dtype=np.float64)
        vol = np.array([c['volume'] for c in session_candles], dtype=np.float64)
        total_vol = np.sum(vol)

        return np.sum(tp * vol) / total_vol if total_vol > 0 else candles[-1]['close']

# ==================== ICT-LEVEL MARKET STRUCTURE ====================
class MarketStructureDetector:
    def __init__(self, lookback: int = 50):
        self.lookback = lookback
        self.logger = setup_logger('MarketStructure')

    def analyze(self, pair: str, candles: List[dict]) -> Optional[Dict]:
        if len(candles) < self.lookback:
            return None

        recent = candles[-self.lookback:]

        swing_highs = self._find_true_swings(recent, 'high')
        swing_lows = self._find_true_swings(recent, 'low')

        trend = self._determine_trend(swing_highs, swing_lows)
        bos = self._detect_true_bos(recent, swing_highs, swing_lows)
        choch = self._detect_true_choch(recent, swing_highs, swing_lows)
        liquidity_grab = self._detect_liquidity_grab(recent, swing_highs, swing_lows)
        fvg = self._detect_displacement_fvg(recent)

        return {
            'trend': trend,
            'bos': bos,
            'choch': choch,
            'liquidity_grab': liquidity_grab,
            'fvg': fvg,
            'swing_highs': swing_highs,
            'swing_lows': swing_lows
        }

    def _find_true_swings(self, candles: List[dict], point_type: str) -> List[Tuple[int, float]]:
        """True swing logic with displacement and confirmation"""
        swings = []
        data = [c['high'] if point_type == 'high' else c['low'] for c in candles]

        for i in range(Config.SWING_CONFIRMATION_CANDLES, len(data) - Config.SWING_CONFIRMATION_CANDLES):
            # Skip high latency candles
            if candles[i].get('latency_ms', 0) > Config.HIGH_LATENCY_MS:
                continue

            is_swing = False

            if point_type == 'high':
                if all(data[i] > data[i - j] for j in range(1, Config.SWING_CONFIRMATION_CANDLES + 1)) and \
                   all(data[i] > data[i + j] for j in range(1, Config.SWING_CONFIRMATION_CANDLES + 1)):

                    displacement = abs(candles[i]['close'] - candles[i]['open']) / candles[i]['close']
                    if displacement >= Config.DISPLACEMENT_THRESHOLD:

                        price_range = max(data[max(0, i - 10):i + 1]) - min(data[max(0, i - 10):i + 1])
                        if price_range / candles[i]['close'] > Config.NOISE_ZONE_THRESHOLD:

                            equal_highs = sum(1 for j in range(max(0, i - 5), min(len(data), i + 5)) 
                                            if abs(data[j] - data[i]) / data[i] < 0.0002)
                            if equal_highs <= 2:
                                is_swing = True
            else:
                if all(data[i] < data[i - j] for j in range(1, Config.SWING_CONFIRMATION_CANDLES + 1)) and \
                   all(data[i] < data[i + j] for j in range(1, Config.SWING_CONFIRMATION_CANDLES + 1)):

                    displacement = abs(candles[i]['close'] - candles[i]['open']) / candles[i]['close']
                    if displacement >= Config.DISPLACEMENT_THRESHOLD:

                        price_range = max(data[max(0, i - 10):i + 1]) - min(data[max(0, i - 10):i + 1])
                        if price_range / candles[i]['close'] > Config.NOISE_ZONE_THRESHOLD:

                            equal_lows = sum(1 for j in range(max(0, i - 5), min(len(data), i + 5)) 
                                           if abs(data[j] - data[i]) / data[i] < 0.0002)
                            if equal_lows <= 2:
                                is_swing = True

            if is_swing:
                swings.append((i, data[i]))

        return swings[-10:]

    def _determine_trend(self, swing_highs: List, swing_lows: List) -> str:
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return 'RANGING'

        higher_highs = swing_highs[-1][1] > swing_highs[-2][1]
        higher_lows = swing_lows[-1][1] > swing_lows[-2][1]

        if higher_highs and higher_lows:
            return 'BULLISH'
        elif not higher_highs and not higher_lows:
            return 'BEARISH'
        else:
            return 'RANGING'

    def _detect_true_bos(self, candles: List[dict], swing_highs: List, swing_lows: List) -> Optional[str]:
        """BOS with latency and massive wick rejection"""
        if len(candles) < 10:
            return None

        recent_candles = candles[-5:]

        # Bullish BOS
        if len(swing_highs) >= 1:
            last_high = swing_highs[-1][1]

            for candle in recent_candles:
                # Reject high latency
                if candle.get('latency_ms', 0) > Config.HIGH_LATENCY_MS:
                    continue

                # Reject massive wick candles
                wick_size = candle['high'] - max(candle['open'], candle['close'])
                body_size = abs(candle['close'] - candle['open'])
                if body_size > 0 and wick_size / body_size > 5:
                    continue

                if candle['close'] > last_high:
                    displacement = abs(candle['close'] - candle['open']) / candle['close']
                    if displacement >= Config.DISPLACEMENT_THRESHOLD:
                        if candle['close'] > candle['open']:
                            wick_rejection = (candle['high'] - candle['close']) / (candle['high'] - candle['low'])
                            if wick_rejection < 0.4:
                                return 'BULLISH_BOS'

        # Bearish BOS
        if len(swing_lows) >= 1:
            last_low = swing_lows[-1][1]

            for candle in recent_candles:
                if candle.get('latency_ms', 0) > Config.HIGH_LATENCY_MS:
                    continue

                wick_size = min(candle['open'], candle['close']) - candle['low']
                body_size = abs(candle['close'] - candle['open'])
                if body_size > 0 and wick_size / body_size > 5:
                    continue

                if candle['close'] < last_low:
                    displacement = abs(candle['close'] - candle['open']) / candle['close']
                    if displacement >= Config.DISPLACEMENT_THRESHOLD:
                        if candle['close'] < candle['open']:
                            wick_rejection = (candle['close'] - candle['low']) / (candle['high'] - candle['low'])
                            if wick_rejection < 0.4:
                                return 'BEARISH_BOS'

        return None

    def _detect_true_choch(self, candles: List[dict], swing_highs: List, swing_lows: List) -> Optional[str]:
        """CHoCH with 2-candle confirmation"""
        if len(swing_highs) < 2 or len(swing_lows) < 2 or len(candles) < 15:
            return None

        current_price = candles[-1]['close']
        recent = candles[-10:]

        # Bearish CHoCH
        if len(swing_highs) >= 2:
            recent_high = swing_highs[-1][1]
            prev_low = swing_lows[-1][1] if swing_lows else None

            swept = False
            for candle in recent[-5:]:
                if candle['high'] > recent_high and candle['close'] < recent_high:
                    wick_size = candle['high'] - candle['close']
                    body_size = abs(candle['close'] - candle['open'])
                    if wick_size > body_size * Config.MIN_WICK_BODY_RATIO:
                        swept = True
                        break

            if swept and prev_low and current_price < prev_low:
                # Confirm last 2 candles show bearish trend
                if all(c['close'] < c['open'] for c in candles[-2:]):
                    return 'BEARISH_CHOCH'

        # Bullish CHoCH
        if len(swing_lows) >= 2:
            recent_low = swing_lows[-1][1]
            prev_high = swing_highs[-1][1] if swing_highs else None

            swept = False
            for candle in recent[-5:]:
                if candle['low'] < recent_low and candle['close'] > recent_low:
                    wick_size = candle['close'] - candle['low']
                    body_size = abs(candle['close'] - candle['open'])
                    if wick_size > body_size * Config.MIN_WICK_BODY_RATIO:
                        swept = True
                        break

            if swept and prev_high and current_price > prev_high:
                if all(c['close'] > c['open'] for c in candles[-2:]):
                    return 'BULLISH_CHOCH'

        return None

    def _detect_liquidity_grab(self, candles: List[dict], swing_highs: List, swing_lows: List) -> Optional[Dict]:
        """Liquidity grab with strict wick:body ratio"""
        if len(candles) < 10 or not swing_highs or not swing_lows:
            return None

        recent = candles[-5:]

        for candle in recent:
            # Buy-side grab
            if len(swing_lows) > 0:
                recent_low = swing_lows[-1][1]

                if candle['low'] < recent_low and candle['close'] > recent_low:
                    wick_size = candle['close'] - candle['low']
                    body_size = abs(candle['close'] - candle['open'])

                    if body_size > 0 and wick_size / body_size >= Config.MIN_WICK_BODY_RATIO:
                        return {
                            'type': 'BUY_SIDE_GRAB',
                            'level': recent_low,
                            'confidence': 0.8
                        }

            # Sell-side grab
            if len(swing_highs) > 0:
                recent_high = swing_highs[-1][1]

                if candle['high'] > recent_high and candle['close'] < recent_high:
                    wick_size = candle['high'] - candle['close']
                    body_size = abs(candle['close'] - candle['open'])

                    if body_size > 0 and wick_size / body_size >= Config.MIN_WICK_BODY_RATIO:
                        return {
                            'type': 'SELL_SIDE_GRAB',
                            'level': recent_high,
                            'confidence': 0.8
                        }

        return None

    def _detect_displacement_fvg(self, candles: List[dict]) -> List[Dict]:
        """FVG with news spike filter"""
        fvgs = []

        # Pre-calculate average volume
        avg_volume = np.mean([c['volume'] for c in candles[-50:]])

        for i in range(len(candles) - 2):
            c1, c2, c3 = candles[i], candles[i + 1], candles[i + 2]

            # Filter news spikes
            if c2['volume'] > avg_volume * Config.VOLATILITY_SPIKE_MULTIPLIER:
                continue

            displacement = abs(c2['close'] - c2['open']) / c2['close']

            if displacement >= Config.FVG_DISPLACEMENT_MIN:
                # Bullish FVG
                if c1['high'] < c3['low']:
                    gap_size = c3['low'] - c1['high']
                    if gap_size / c2['close'] > Config.FVG_MIN_SIZE:
                        mitigated = any(candles[j]['low'] <= c3['low'] for j in range(i + 3, len(candles)))

                        fvgs.append({
                            'type': 'BULLISH',
                            'top': c3['low'],
                            'bottom': c1['high'],
                            'size': gap_size,
                            'mitigated': mitigated,
                            'displacement': displacement
                        })

                # Bearish FVG
                elif c1['low'] > c3['high']:
                    gap_size = c1['low'] - c3['high']
                    if gap_size / c2['close'] > Config.FVG_MIN_SIZE:
                        mitigated = any(candles[j]['high'] >= c1['low'] for j in range(i + 3, len(candles)))

                        fvgs.append({
                            'type': 'BEARISH',
                            'top': c1['low'],
                            'bottom': c3['high'],
                            'size': gap_size,
                            'mitigated': mitigated,
                            'displacement': displacement
                        })

        unmitigated = [f for f in fvgs if not f['mitigated']]
        return unmitigated[-5:]

# ==================== REAL ORDERFLOW ENGINE ====================
class OrderflowEngine:
    def __init__(self):
        self.prev_orderbooks: Dict[str, Dict] = {}
        self.cvd_history: Dict[str, deque] = {}
        self.dcvd_history: Dict[str, deque] = {}
        self.imbalance_history: Dict[str, deque] = {}
        self.iceberg_timestamps: Dict[str, deque] = {}
        self.logger = setup_logger('OrderflowEngine')

    def analyze(self, pair: str, orderbook: Dict, candles: List[dict], slope_regime: str = 'RANGING') -> Dict:
        if not orderbook or 'bids' not in orderbook or len(candles) < 20:
            return {}

        # Initialize histories
        if pair not in self.cvd_history:
            self.cvd_history[pair] = deque(maxlen=100)
        if pair not in self.dcvd_history:
            self.dcvd_history[pair] = deque(maxlen=Config.ORDERFLOW_DEBOUNCE_COUNT + 5)
        if pair not in self.imbalance_history:
            self.imbalance_history[pair] = deque(maxlen=10)
        if pair not in self.iceberg_timestamps:
            self.iceberg_timestamps[pair] = deque(maxlen=Config.ICEBERG_CONFIRM_COUNT * 2)

        bids = orderbook['bids']
        asks = orderbook['asks']

        # MODERATE STRICTNESS ADJUSTMENT: pass slope_regime for adaptive CVD debounce
        cvd_data = self._calculate_cvd(pair, candles, slope_regime)
        imbalance = self._calculate_depth_weighted_imbalance(pair, bids, asks, orderbook.get('timestamp', time.time() * 1000))
        iceberg = self._detect_iceberg(pair, orderbook)
        stop_run = self._detect_stop_run(pair, orderbook, candles)
        aggression = self._detect_aggression_pulses(cvd_data)

        self.prev_orderbooks[pair] = orderbook

        return {
            'cvd': cvd_data,
            'imbalance': imbalance,
            'iceberg': iceberg,
            'stop_run': stop_run,
            'aggression': aggression
        }

    def _calculate_cvd(self, pair: str, candles: List[dict], slope_regime: str = 'RANGING') -> Dict:
        """Tick-by-tick CVD with debounce validation"""
        if len(candles) < 20:
            return {}

        recent = candles[-20:]

        # Vectorized aggression classification
        aggressive_buys = []
        aggressive_sells = []

        closes = np.array([c['close'] for c in recent], dtype=np.float64)
        lows = np.array([c['low'] for c in recent], dtype=np.float64)
        highs = np.array([c['high'] for c in recent], dtype=np.float64)
        volumes = np.array([c['volume'] for c in recent], dtype=np.float64)

        ranges = highs - lows
        close_positions = np.where(ranges > 0, (closes - lows) / ranges, 0.5)

        for i, pos in enumerate(close_positions):
            vol = volumes[i]
            if pos > 0.7:
                aggressive_buys.append(vol * pos)
                aggressive_sells.append(vol * (1 - pos))
            elif pos < 0.3:
                aggressive_sells.append(vol * (1 - pos))
                aggressive_buys.append(vol * pos)
            else:
                aggressive_buys.append(vol * 0.5)
                aggressive_sells.append(vol * 0.5)

        cvd_values = np.cumsum(np.array(aggressive_buys) - np.array(aggressive_sells))
        self.cvd_history[pair].extend(cvd_values[-5:])

        # Calculate derivative with debounce
        dcvd = 0
        if len(self.cvd_history[pair]) >= 5:
            recent_cvd = list(self.cvd_history[pair])[-5:]
            dcvd = (recent_cvd[-1] - recent_cvd[0]) / 5
            self.dcvd_history[pair].append(dcvd)

        current_cvd = cvd_values[-1]
        impulse = abs(dcvd) > np.std(cvd_values) * 1.5 if len(cvd_values) > 1 else False

        # MODERATE STRICTNESS ADJUSTMENT: adaptive debounce based on slope_regime
        debounced_trend = self._validate_cvd_trend(pair, slope_regime)

        buying_pressure = sum(aggressive_buys[-10:])
        selling_pressure = sum(aggressive_sells[-10:])

        return {
            'cvd': current_cvd,
            'dcvd': dcvd,
            'impulse': impulse,
            'buying_pressure': buying_pressure,
            'selling_pressure': selling_pressure,
            'trend': debounced_trend
        }

    def _validate_cvd_trend(self, pair: str, slope_regime: str = 'RANGING') -> str:
        """MODERATE STRICTNESS ADJUSTMENT: require 1 confirmation if slope_regime != RANGING, else 2"""
        # Adaptive debounce count based on market regime
        if slope_regime != 'RANGING':
            required_count = 1  # Less strict in trending markets
        else:
            required_count = Config.ORDERFLOW_DEBOUNCE_COUNT  # Keep strict in ranging
        
        if len(self.dcvd_history[pair]) < required_count:
            return 'NEUTRAL'

        recent_dcvd = list(self.dcvd_history[pair])[-required_count:]

        if all(d > 0 for d in recent_dcvd):
            return 'BULLISH'
        elif all(d < 0 for d in recent_dcvd):
            return 'BEARISH'
        else:
            return 'NEUTRAL'

    def _calculate_depth_weighted_imbalance(self, pair: str, bids: List, asks: List, timestamp: float) -> Dict:
        """Depth imbalance with persistence check"""
        if not bids or not asks:
            return {'ratio': 0.5, 'direction': 'NEUTRAL', 'strength': 0, 'persistent': False}

        # Vectorized calculation
        bid_prices = np.array([b[0] for b in bids[:20]], dtype=np.float64)
        bid_qtys = np.array([b[1] for b in bids[:20]], dtype=np.float64)
        ask_prices = np.array([a[0] for a in asks[:20]], dtype=np.float64)
        ask_qtys = np.array([a[1] for a in asks[:20]], dtype=np.float64)

        weights = 1 / (1 + np.arange(20) * 0.1)

        weighted_bid_volume = np.sum(bid_qtys * weights)
        weighted_ask_volume = np.sum(ask_qtys * weights)

        total = weighted_bid_volume + weighted_ask_volume
        if total == 0:
            return {'ratio': 0.5, 'direction': 'NEUTRAL', 'strength': 0, 'persistent': False}

        bid_ratio = weighted_bid_volume / total
        strength = abs(bid_ratio - 0.5) * 2

        if bid_ratio > 0.7:
            direction = 'STRONG_BUY'
        elif bid_ratio > 0.6:
            direction = 'BUY'
        elif bid_ratio < 0.3:
            direction = 'STRONG_SELL'
        elif bid_ratio < 0.4:
            direction = 'SELL'
        else:
            direction = 'NEUTRAL'

        # Check persistence
        self.imbalance_history[pair].append((timestamp, direction))
        persistent = self._check_imbalance_persistence(pair, timestamp)

        return {
            'ratio': bid_ratio,
            'direction': direction,
            'strength': strength,
            'persistent': persistent
        }

    def _check_imbalance_persistence(self, pair: str, current_timestamp: float) -> bool:
        """Check if imbalance persists for 200ms"""
        if len(self.imbalance_history[pair]) < 2:
            return False

        recent = list(self.imbalance_history[pair])
        latest_direction = recent[-1][1]

        # Check if same direction within 200ms window
        persistent_count = 0
        for ts, direction in reversed(recent):
            if current_timestamp - ts > Config.DEPTH_PERSIST_MS:
                break
            if direction == latest_direction:
                persistent_count += 1

        return persistent_count >= 2

    def _detect_iceberg(self, pair: str, orderbook: Dict) -> Optional[str]:
        """Iceberg with 2 confirmations in 3 seconds"""
        if pair not in self.prev_orderbooks:
            return None

        prev_ob = self.prev_orderbooks[pair]
        if 'bids' not in prev_ob or 'asks' not in prev_ob:
            return None

        current_bids = orderbook['bids']
        current_asks = orderbook['asks']
        prev_bids = prev_ob['bids']
        prev_asks = prev_ob['asks']

        current_time = time.time()

        # Check bid iceberg
        if len(current_bids) > 0 and len(prev_bids) > 0:
            curr_bid_price, curr_bid_qty = current_bids[0]
            prev_bid_price, prev_bid_qty = prev_bids[0]

            if abs(curr_bid_price - prev_bid_price) / prev_bid_price < 0.0001:
                if curr_bid_qty > prev_bid_qty * 1.5:
                    self.iceberg_timestamps[pair].append((current_time, 'BID'))

        # Check ask iceberg
        if len(current_asks) > 0 and len(prev_asks) > 0:
            curr_ask_price, curr_ask_qty = current_asks[0]
            prev_ask_price, prev_ask_qty = prev_asks[0]

            if abs(curr_ask_price - prev_ask_price) / prev_ask_price < 0.0001:
                if curr_ask_qty > prev_ask_qty * 1.5:
                    self.iceberg_timestamps[pair].append((current_time, 'ASK'))

        # Validate: need 2 confirmations within 3 seconds
        return self._validate_iceberg(pair, current_time)

    def _validate_iceberg(self, pair: str, current_time: float) -> Optional[str]:
        """Require 2 iceberg detections within 3 seconds"""
        recent = [(t, side) for t, side in self.iceberg_timestamps[pair] if current_time - t <= Config.ICEBERG_WINDOW_SEC]

        bid_count = sum(1 for _, side in recent if side == 'BID')
        ask_count = sum(1 for _, side in recent if side == 'ASK')

        if bid_count >= Config.ICEBERG_CONFIRM_COUNT:
            return 'BID_ICEBERG'
        elif ask_count >= Config.ICEBERG_CONFIRM_COUNT:
            return 'ASK_ICEBERG'

        return None

    def _detect_stop_run(self, pair: str, orderbook: Dict, candles: List[dict]) -> Optional[str]:
        """Detect stop-runs"""
        if len(candles) < 5:
            return None

        recent_candle = candles[-1]
        volume = recent_candle['volume']

        avg_volume = np.mean([c['volume'] for c in candles[-10:-1]])

        if volume > avg_volume * 3:
            bids = orderbook['bids']
            asks = orderbook['asks']

            if len(bids) > 0 and len(asks) > 0:
                spread = asks[0][0] - bids[0][0]
                mid_price = (asks[0][0] + bids[0][0]) / 2
                spread_pct = spread / mid_price

                if spread_pct > 0.001:
                    if recent_candle['close'] > recent_candle['open']:
                        return 'BUY_STOP_RUN'
                    else:
                        return 'SELL_STOP_RUN'

        return None

    def _detect_aggression_pulses(self, cvd_data: Dict) -> Dict:
        """Aggression with follow-through"""
        if not cvd_data:
            return {'detected': False}

        dcvd = cvd_data.get('dcvd', 0)
        impulse = cvd_data.get('impulse', False)

        if impulse and abs(dcvd) > 0:
            direction = 'BUY' if dcvd > 0 else 'SELL'

            return {
                'detected': True,
                'direction': direction,
                'strength': abs(dcvd),
                'has_followthrough': impulse
            }

        return {'detected': False}

# ==================== WEIGHTED PROBABILITY ENGINE ====================
class ProbabilityEngine:
    def __init__(self, config):
        self.config = config
        self.logger = setup_logger('ProbabilityEngine')
        self.volatility_modifier_history = deque(maxlen=Config.EMA_SMOOTH_PERIOD)
        self.session_modifier_history = deque(maxlen=Config.EMA_SMOOTH_PERIOD)

    def calculate_probabilities(self, structure: Dict, vwap: Dict, atr: Dict, orderflow: Dict, session_phase: str, session_strength: float) -> Dict:
        """Optimized probability calculation with normalization and regularization"""

        # Component scores (normalized before weighting)
        trend_score = self._score_trend(structure)
        vwap_score = self._score_vwap(vwap, atr)
        orderflow_score = self._score_orderflow(orderflow)
        structure_score = self._score_structure(structure)

        # Normalize scores
        trend_score = self._normalize_score(trend_score)
        vwap_score = self._normalize_score(vwap_score)
        orderflow_score = self._normalize_score(orderflow_score)
        structure_score = self._normalize_score(structure_score)

        # Weighted combination
        long_raw = (
            trend_score['long'] * self.config.WEIGHT_TREND +
            vwap_score['long'] * self.config.WEIGHT_VWAP +
            orderflow_score['long'] * self.config.WEIGHT_ORDERFLOW +
            structure_score['long'] * self.config.WEIGHT_STRUCTURE
        )

        short_raw = (
            trend_score['short'] * self.config.WEIGHT_TREND +
            vwap_score['short'] * self.config.WEIGHT_VWAP +
            orderflow_score['short'] * self.config.WEIGHT_ORDERFLOW +
            structure_score['short'] * self.config.WEIGHT_STRUCTURE
        )

        # Apply L2 regularization
        long_raw = long_raw * (1 - Config.L2_REGULARIZATION)
        short_raw = short_raw * (1 - Config.L2_REGULARIZATION)

        # EMA-smoothed modifiers
        volatility_modifier = self._get_volatility_modifier(atr, vwap)
        smoothed_vol_long = self._smooth_modifier(volatility_modifier['long'], self.volatility_modifier_history)
        smoothed_vol_short = self._smooth_modifier(volatility_modifier['short'], self.volatility_modifier_history)

        smoothed_session = self._smooth_modifier(session_strength, self.session_modifier_history)

        # Apply modifiers
        long_adjusted = long_raw * smoothed_vol_long * smoothed_session
        short_adjusted = short_raw * smoothed_vol_short * smoothed_session

        # Clip before sigmoid
        long_adjusted = np.clip(long_adjusted, 0.05, 0.95)
        short_adjusted = np.clip(short_adjusted, 0.05, 0.95)

        # Sigmoid
        long_prob = self._sigmoid(long_adjusted)
        short_prob = self._sigmoid(short_adjusted)

        # Normalize
        total = long_prob + short_prob
        if total > 0:
            long_prob = long_prob / total
            short_prob = short_prob / total

        return {
            'long_probability': long_prob,
            'short_probability': short_prob,
            'long_raw': long_raw,
            'short_raw': short_raw,
            'component_scores': {
                'trend': trend_score,
                'vwap': vwap_score,
                'orderflow': orderflow_score,
                'structure': structure_score
            },
            'modifiers': {
                'volatility': {'long': smoothed_vol_long, 'short': smoothed_vol_short},
                'session_strength': smoothed_session
            }
        }

    def _normalize_score(self, score: Dict) -> Dict:
        """Normalize component scores before weighting"""
        total = score['long'] + score['short']
        if total == 0:
            return {'long': 0.5, 'short': 0.5}
        return {
            'long': score['long'] / total,
            'short': score['short'] / total
        }

    def _smooth_modifier(self, value: float, history: deque) -> float:
        """EMA smoothing for modifiers"""
        history.append(value)
        return ema_smooth(history, Config.EMA_SMOOTH_PERIOD)

    def _score_trend(self, structure: Dict) -> Dict:
        trend = structure.get('trend', 'RANGING')

        if trend == 'BULLISH':
            return {'long': 1.0, 'short': 0.0}
        elif trend == 'BEARISH':
            return {'long': 0.0, 'short': 1.0}
        else:
            return {'long': 0.5, 'short': 0.5}

    def _score_vwap(self, vwap: Dict, atr: Dict) -> Dict:
        position = vwap.get('position', 'NEUTRAL')
        slope_regime = vwap.get('slope_regime', 'RANGING')
        volatility_regime = atr.get('regime', 'NORMAL')

        long_score = 0.5
        short_score = 0.5

        if slope_regime == 'RANGING':
            if position == 'EXTREME_OVERSOLD':
                long_score = 0.9
                short_score = 0.1
            elif position == 'OVERSOLD':
                long_score = 0.75
                short_score = 0.25
            elif position == 'EXTREME_OVERBOUGHT':
                long_score = 0.1
                short_score = 0.9
            elif position == 'OVERBOUGHT':
                long_score = 0.25
                short_score = 0.75
        else:
            if position in ['EXTREME_OVERSOLD', 'OVERSOLD']:
                long_score = 0.6
                short_score = 0.4
            elif position in ['EXTREME_OVERBOUGHT', 'OVERBOUGHT']:
                long_score = 0.4
                short_score = 0.6

        return {'long': long_score, 'short': short_score}

    def _score_orderflow(self, orderflow: Dict) -> Dict:
        cvd_data = orderflow.get('cvd', {})
        imbalance = orderflow.get('imbalance', {})
        aggression = orderflow.get('aggression', {})

        long_score = 0.5
        short_score = 0.5

        # Only count if debounced
        cvd_trend = cvd_data.get('trend', 'NEUTRAL')
        if cvd_trend == 'BULLISH':
            long_score += 0.2
        elif cvd_trend == 'BEARISH':
            short_score += 0.2

        # Only count if persistent
        if imbalance.get('persistent', False):
            imb_direction = imbalance.get('direction', 'NEUTRAL')
            imb_strength = imbalance.get('strength', 0)

            if imb_direction == 'STRONG_BUY':
                long_score += 0.3 * imb_strength
            elif imb_direction == 'BUY':
                long_score += 0.15 * imb_strength
            elif imb_direction == 'STRONG_SELL':
                short_score += 0.3 * imb_strength
            elif imb_direction == 'SELL':
                short_score += 0.15 * imb_strength

        if aggression.get('detected', False) and aggression.get('has_followthrough', False):
            if aggression['direction'] == 'BUY':
                long_score += 0.2
            else:
                short_score += 0.2

        long_score = min(1.0, long_score)
        short_score = min(1.0, short_score)

        return {'long': long_score, 'short': short_score}

    def _score_structure(self, structure: Dict) -> Dict:
        bos = structure.get('bos')
        choch = structure.get('choch')
        liq_grab = structure.get('liquidity_grab')
        fvgs = structure.get('fvg', [])

        long_score = 0.5
        short_score = 0.5

        if bos == 'BULLISH_BOS':
            long_score += 0.3
        elif bos == 'BEARISH_BOS':
            short_score += 0.3

        if choch == 'BULLISH_CHOCH':
            long_score += 0.25
        elif choch == 'BEARISH_CHOCH':
            short_score += 0.25

        if liq_grab:
            if liq_grab['type'] == 'BUY_SIDE_GRAB':
                long_score += 0.2 * liq_grab.get('confidence', 0.5)
            elif liq_grab['type'] == 'SELL_SIDE_GRAB':
                short_score += 0.2 * liq_grab.get('confidence', 0.5)

        for fvg in fvgs:
            if not fvg['mitigated']:
                if fvg['type'] == 'BULLISH':
                    long_score += 0.1
                else:
                    short_score += 0.1

        long_score = min(1.0, long_score)
        short_score = min(1.0, short_score)

        return {'long': long_score, 'short': short_score}

    def _get_volatility_modifier(self, atr: Dict, vwap: Dict) -> Dict:
        regime = atr.get('regime', 'NORMAL')
        slope_regime = vwap.get('slope_regime', 'RANGING')

        long_mod = 1.0
        short_mod = 1.0

        if regime == 'HIGH':
            if slope_regime == 'RANGING':
                long_mod *= 0.5
                short_mod *= 0.5
            else:
                long_mod *= 1.2
                short_mod *= 1.2
        elif regime == 'LOW':
            if slope_regime == 'TRENDING':
                long_mod *= 0.5
                short_mod *= 0.5
            else:
                long_mod *= 1.1
                short_mod *= 1.1

        return {'long': long_mod, 'short': short_mod}

    def _sigmoid(self, x: float) -> float:
        return 1 / (1 + np.exp(-x * 5))

# ==================== WEBSOCKET MANAGER ====================
class WebSocketManager:
    def __init__(self, base_url: str, pairs: List[str]):
        self.base_url = base_url
        self.pairs = pairs
        self.connections: Dict[str, websockets.WebSocketClientProtocol] = {}
        self.kline_callbacks: Dict[str, List[Callable]] = {}
        self.orderbook_callbacks: Dict[str, List[Callable]] = {}
        self.running = False

        self.kline_data: Dict[str, deque] = {pair: deque(maxlen=200) for pair in pairs}
        self.orderbooks: Dict[str, Dict] = {pair: {'bids': [], 'asks': []} for pair in pairs}

        self.latency_stats: Dict[str, deque] = {pair: deque(maxlen=100) for pair in pairs}
        self.last_message_time: Dict[str, float] = {}
        self.heartbeat_tasks: Dict[str, asyncio.Task] = {}
        self.logger = setup_logger('WebSocketManager')

    async def connect(self, pair: str, stream_type: str = 'kline'):
        connection_key = f"{pair}_{stream_type}"

        # Prevent double connections
        if connection_key in self.connections and not self.connections[connection_key].closed:
            self.logger.debug(f"{pair} {stream_type} already connected")
            return

        if stream_type == 'kline':
            stream = f"{pair.lower()}@kline_1m"
        elif stream_type == 'depth':
            stream = f"{pair.lower()}@depth20@100ms"
        else:
            return

        url = f"{self.base_url}/ws/{stream}"

        try:
            ws = await websockets.connect(url, ping_interval=None)
            self.connections[connection_key] = ws
            self.last_message_time[connection_key] = time.time()
            self.logger.info(f"Connected to {pair} {stream_type} stream")

            # Start heartbeat
            heartbeat_task = asyncio.create_task(self._heartbeat(connection_key, ws))
            self.heartbeat_tasks[connection_key] = heartbeat_task

            # Start listener
            asyncio.create_task(self._listen(pair, ws, stream_type, connection_key))
        except Exception as e:
            self.logger.error(f"Failed to connect to {pair} {stream_type}: {e}")
            await self._reconnect_with_backoff(pair, stream_type)

    async def _heartbeat(self, connection_key: str, ws: websockets.ClientConnection):
        """Send ping every 10 seconds and check for stale streams"""
        while self.running and not ws.closed:
            try:
                await asyncio.sleep(Config.HEARTBEAT_INTERVAL)

                # Check for stale stream
                time_since_last = (time.time() - self.last_message_time.get(connection_key, time.time())) * 1000
                if time_since_last > Config.STALE_THRESHOLD_MS:
                    self.logger.warning(f"{connection_key}: Stale stream detected ({time_since_last:.0f}ms), reconnecting")
                    await ws.close()
                    pair, stream_type = connection_key.rsplit('_', 1)
                    await self._reconnect_with_backoff(pair, stream_type)
                    break

                # Send ping
                await ws.ping()
            except Exception as e:
                self.logger.error(f"{connection_key}: Heartbeat error: {e}")
                break

    async def _listen(self, pair: str, ws: websockets.ClientConnection, stream_type: str, connection_key: str):
        try:
            async for message in ws:
                self.last_message_time[connection_key] = time.time()

                try:
                    data = json.loads(message)

                    if stream_type == 'kline':
                        await self._process_kline(pair, data)
                    elif stream_type == 'depth':
                        await self._process_orderbook(pair, data)
                except Exception as e:
                    self.logger.error(f"{connection_key}: Error processing message: {e}")
                    continue

        except websockets.exceptions.ConnectionClosed as e:
            if 1008 in str(e):
                self.logger.warning(f"{connection_key}: Rate limit closure detected")
            else:
                self.logger.warning(f"{connection_key}: Connection closed: {e}")

            if self.running:
                await self._reconnect_with_backoff(pair, stream_type)
        except Exception as e:
            self.logger.error(f"{connection_key}: Listener error: {e}")
            if self.running:
                await self._reconnect_with_backoff(pair, stream_type)

    async def _reconnect_with_backoff(self, pair: str, stream_type: str):
        """Reconnect with jittered exponential backoff"""
        base_delay = Config.RECONNECT_DELAY
        max_delay = 60
        attempt = 0

        while self.running and attempt < 5:
            delay = min(base_delay * (2 ** attempt), max_delay)
            jitter = random.uniform(0, delay * 0.3)
            total_delay = delay + jitter

            self.logger.info(f"{pair} {stream_type}: Reconnecting in {total_delay:.1f}s (attempt {attempt + 1})")
            await asyncio.sleep(total_delay)

            try:
                await self.connect(pair, stream_type)
                return
            except Exception as e:
                self.logger.error(f"{pair} {stream_type}: Reconnect failed: {e}")
                attempt += 1

        self.logger.error(f"{pair} {stream_type}: Max reconnection attempts reached")

    async def _process_kline(self, pair: str, data: dict):
        if 'k' not in data:
            return

        receive_time = time.time() * 1000
        k = data['k']
        event_time = data.get('E', receive_time)

        latency = receive_time - event_time
        self.latency_stats[pair].append(latency)

        candle = {
            'timestamp': k['t'],
            'open': float(k['o']),
            'high': float(k['h']),
            'low': float(k['l']),
            'close': float(k['c']),
            'volume': float(k['v']),
            'is_closed': k['x'],
            'trades': k['n'],
            'latency_ms': latency
        }

        if candle['is_closed']:
            self.kline_data[pair].append(candle)

            if pair in self.kline_callbacks:
                for callback in self.kline_callbacks[pair]:
                    try:
                        asyncio.create_task(callback(pair, candle))
                    except Exception as e:
                        self.logger.error(f"{pair}: Kline callback error: {e}")

    async def _process_orderbook(self, pair: str, data: dict):
        if 'b' not in data or 'a' not in data:
            return

        receive_time = time.time() * 1000
        event_time = data.get('E', receive_time)
        latency = receive_time - event_time

        bids = [[float(price), float(qty)] for price, qty in data['b'][:20]]
        asks = [[float(price), float(qty)] for price, qty in data['a'][:20]]

        self.orderbooks[pair] = {
            'bids': bids,
            'asks': asks,
            'timestamp': data['E'],
            'latency_ms': latency
        }

        if pair in self.orderbook_callbacks:
            for callback in self.orderbook_callbacks[pair]:
                try:
                    asyncio.create_task(callback(pair, self.orderbooks[pair]))
                except Exception as e:
                    self.logger.error(f"{pair}: Orderbook callback error: {e}")

    def register_kline_callback(self, pair: str, callback: Callable):
        if pair not in self.kline_callbacks:
            self.kline_callbacks[pair] = []
        self.kline_callbacks[pair].append(callback)

    def register_orderbook_callback(self, pair: str, callback: Callable):
        if pair not in self.orderbook_callbacks:
            self.orderbook_callbacks[pair] = []
        self.orderbook_callbacks[pair].append(callback)

    def get_recent_candles(self, pair: str, count: int = 50) -> List[dict]:
        if pair not in self.kline_data:
            return []
        return list(self.kline_data[pair])[-count:]

    def get_orderbook(self, pair: str) -> Optional[Dict]:
        return self.orderbooks.get(pair)

    async def start(self):
        self.running = True
        self.logger.info(f"Starting WebSocket connections for {len(self.pairs)} pairs...")

        tasks = []
        for pair in self.pairs:
            tasks.append(self.connect(pair, 'kline'))
            tasks.append(self.connect(pair, 'depth'))

        await asyncio.gather(*tasks)

    async def stop(self):
        self.running = False

        # Cancel heartbeat tasks
        for task in self.heartbeat_tasks.values():
            task.cancel()

        # Close connections
        for ws in self.connections.values():
            await ws.close()

        self.logger.info("All WebSocket connections closed")

# ==================== PRE-SIGNAL VALIDATION LAYER ====================
class PreSignalValidator:
    def __init__(self):
        self.logger = setup_logger('PreSignalValidator')

    def validate(self, pair: str, candles: List[dict], structure: Dict, vwap: Dict, orderflow: Dict, atr: Dict, direction: str, orderbook: Dict = None) -> Tuple[bool, str]:
        """Enhanced validation with additional safety checks"""
        if len(candles) < 3:
            return False, "Insufficient candle history"

        recent_3 = candles[-3:]
        last_candle = candles[-1]
        last_2_candles = candles[-2:]

        # ===== SOFT CHECKS (relaxed filters applied first) =====
        
        # Enhanced Check 1: Last 2 candles form opposite direction
        if len(last_2_candles) >= 2:
            if direction == 'LONG':
                if all(c['close'] < c['open'] for c in last_2_candles):
                    return False, "Last 2 candles bearish, rejecting LONG signal"
            else:
                if all(c['close'] > c['open'] for c in last_2_candles):
                    return False, "Last 2 candles bullish, rejecting SHORT signal"

        # MODERATE STRICTNESS ADJUSTMENT: News candle detection (>4x wick/body ratio, reduced from 6x)
        body_size = abs(last_candle['close'] - last_candle['open'])
        if body_size > 0:
            upper_wick = last_candle['high'] - max(last_candle['open'], last_candle['close'])
            lower_wick = min(last_candle['open'], last_candle['close']) - last_candle['low']
            max_wick = max(upper_wick, lower_wick)
            if max_wick / body_size > Config.NEWS_CANDLE_WICK_RATIO:
                return False, f"News candle detected (>{Config.NEWS_CANDLE_WICK_RATIO}x wick/body)"

        # MODERATE STRICTNESS ADJUSTMENT: Volume spike detection (>4x average, reduced from 7x)
        if len(candles) >= 20:
            avg_volume = np.mean([c['volume'] for c in candles[-20:-1]])
            if last_candle['volume'] > avg_volume * Config.VOLUME_SPIKE_MULTIPLIER:
                return False, f"Extreme volume spike detected (>{Config.VOLUME_SPIKE_MULTIPLIER}x average)"

        # Check VWAP regime alignment
        vwap_aligned = self._check_vwap_alignment(recent_3, vwap, direction)
        if not vwap_aligned:
            return False, "VWAP regime misalignment"

        # ===== HARD INVALIDATION (strict filters applied last) =====
        
        # Check market structure alignment (KEEP STRICT)
        structure_aligned = self._check_structure_alignment(recent_3, structure, direction)
        if not structure_aligned:
            return False, "Market structure misalignment"

        # Check orderflow direction alignment (KEEP STRICT)
        orderflow_aligned = self._check_orderflow_alignment(orderflow, direction)
        if not orderflow_aligned:
            return False, "Orderflow direction misalignment"

        # Enhanced Check 4: Volatility regime alignment with strict rejection (KEEP STRICT)
        volatility_aligned = self._check_volatility_alignment(atr, vwap, direction)
        if not volatility_aligned:
            return False, "Volatility regime conflict"

        # Enhanced Check 5: Phase-based signal filtering
        phase_aligned = self._check_phase_alignment(vwap, structure, direction)
        if not phase_aligned:
            return False, "Phase misalignment (TRENDING/RANGING conflict)"

        # MODERATE STRICTNESS ADJUSTMENT: NEW SAFETY CHECK - Orderbook spread > 0.15%
        if orderbook and 'bids' in orderbook and 'asks' in orderbook:
            bids = orderbook['bids']
            asks = orderbook['asks']
            if bids and asks:
                best_bid = bids[0][0]
                best_ask = asks[0][0]
                spread_pct = ((best_ask - best_bid) / best_bid) * 100
                if spread_pct > Config.MAX_ORDERBOOK_SPREAD_PCT:
                    return False, f"Orderbook spread too wide ({spread_pct:.3f}% > {Config.MAX_ORDERBOOK_SPREAD_PCT}%)"

        return True, "All validations passed"

    def _check_structure_alignment(self, candles: List[dict], structure: Dict, direction: str) -> bool:
        trend = structure.get('trend', 'RANGING')

        if direction == 'LONG':
            return trend in ['BULLISH', 'RANGING']
        else:
            return trend in ['BEARISH', 'RANGING']

    def _check_vwap_alignment(self, candles: List[dict], vwap: Dict, direction: str) -> bool:
        position = vwap.get('position', 'NEUTRAL')
        slope_regime = vwap.get('slope_regime', 'RANGING')

        if direction == 'LONG':
            if slope_regime == 'TRENDING' and position in ['EXTREME_OVERBOUGHT', 'OVERBOUGHT']:
                return False
        else:
            if slope_regime == 'TRENDING' and position in ['EXTREME_OVERSOLD', 'OVERSOLD']:
                return False

        return True

    def _check_orderflow_alignment(self, orderflow: Dict, direction: str) -> bool:
        cvd = orderflow.get('cvd', {})
        cvd_trend = cvd.get('trend', 'NEUTRAL')

        if direction == 'LONG' and cvd_trend == 'BEARISH':
            return False
        if direction == 'SHORT' and cvd_trend == 'BULLISH':
            return False

        return True

    def _check_volatility_alignment(self, atr: Dict, vwap: Dict, direction: str) -> bool:
        regime = atr.get('regime', 'NORMAL')
        slope_regime = vwap.get('slope_regime', 'RANGING')

        # Enhanced rejection: mean reversion in high volatility
        if regime == 'HIGH' and slope_regime == 'RANGING':
            return False

        # Enhanced rejection: breakouts in low volatility
        if regime == 'LOW' and slope_regime == 'TRENDING':
            return False

        return True

    def _check_phase_alignment(self, vwap: Dict, structure: Dict, direction: str) -> bool:
        """Phase-based signal filtering"""
        # MODERATE STRICTNESS ADJUSTMENT: Allow transitioning trades
        phase = vwap.get('phase', 'TRANSITIONING')
        trend = structure.get('trend', 'RANGING')
        std_dev = vwap.get('std_dev', 0)
        distance = abs(vwap.get('distance', 0))
        slope = abs(vwap.get('slope', 0))

        # TRENDING phase → allow trend continuation + mean-reversion if VWAP distance > 1.8× std
        if phase == 'TRENDING':
            # Allow mean-reversion if distance is extreme
            if std_dev > 0 and distance > (1.8 * std_dev):
                # Mean-reversion allowed when far from VWAP
                pass
            else:
                # Otherwise only trend continuation
                if direction == 'LONG' and trend != 'BULLISH':
                    return False
                if direction == 'SHORT' and trend != 'BEARISH':
                    return False

        # RANGING phase → allow mean-reversion + continuation if slope > slope_threshold
        if phase == 'RANGING':
            # Allow continuation if slope suggests breakout
            if slope > Config.VWAP_SLOPE_THRESHOLD:
                # Continuation allowed
                pass
            else:
                # Otherwise only mean-reversion
                position = vwap.get('position', 'NEUTRAL')
                if direction == 'LONG' and position not in ['OVERSOLD', 'EXTREME_OVERSOLD']:
                    return False
                if direction == 'SHORT' and position not in ['OVERBOUGHT', 'EXTREME_OVERBOUGHT']:
                    return False

        return True

# ==================== STRATEGY ENGINE ====================
class StrategyEngine:
    def __init__(self, config):
        self.config = config
        self.market_structure = MarketStructureDetector(config.LOOKBACK_CANDLES)
        self.vwap_engine = VWAPEngine(config.VWAP_PERIOD, config.VWAP_STD_BANDS)
        self.atr_engine = ATREngine(config.ATR_PERIOD, config.ATR_TP_MULTIPLIERS, config.ATR_SL_MULTIPLIER)
        self.orderflow_engine = OrderflowEngine()
        self.probability_engine = ProbabilityEngine(config)
        self.validator = PreSignalValidator()
        self.logger = setup_logger('StrategyEngine')

    def _get_adaptive_confidence_threshold(self, atr_regime: str) -> float:
        """Adaptive confidence threshold based on ATR regime"""
        # MODERATE STRICTNESS ADJUSTMENT: reduced thresholds to increase signal frequency
        threshold_map = {
            'HIGH': 0.75,      # reduced from 0.80
            'ELEVATED': 0.72,  # reduced from 0.76
            'NORMAL': 0.68,    # reduced from 0.72
            'LOW': 0.63        # reduced from 0.68 (never go below 0.63)
        }
        return threshold_map.get(atr_regime, 0.68)

    def analyze(self, pair: str, candles: List[dict], orderbook: Dict) -> Optional[Dict]:
        if len(candles) < 50:
            return None

        # Get session phase and strength
        session_phase, session_strength = get_session_phase()

        # Filter out no-trade zones (enhanced blocking)
        if session_phase in ['ny_lunch', 'dead_zone']:
            self.logger.debug(f"{pair}: No-trade zone ({session_phase})")
            return None

        # Analyze components
        structure = self.market_structure.analyze(pair, candles)
        vwap_data = self.vwap_engine.calculate(candles)
        atr_data = self.atr_engine.calculate(candles)
        
        # MODERATE STRICTNESS ADJUSTMENT: pass slope_regime to orderflow for adaptive CVD debounce
        slope_regime = vwap_data.get('slope_regime', 'RANGING') if vwap_data else 'RANGING'
        orderflow = self.orderflow_engine.analyze(pair, orderbook, candles, slope_regime)

        if not all([structure, vwap_data, atr_data, orderflow]):
            return None

        # MODERATE STRICTNESS ADJUSTMENT: Asia session filter - allow trades if ATR regime != LOW
        if session_phase == 'asia':
            if atr_data['regime'] == 'LOW':
                # Still block in LOW regime during Asia
                if vwap_data.get('phase') != 'RANGING':
                    self.logger.debug(f"{pair}: Asia session + LOW ATR - only RANGING phase allowed")
                    return None
            # Allow all phases in Asia if ATR regime is not LOW

        # Boost London/NY Open sessions
        if session_phase in ['london_open', 'ny_open']:
            session_strength *= 1.10

        # Apply enhanced latency-aware filtering
        avg_latency = candles[-1].get('latency_ms', 0)
        orderbook_latency = orderbook.get('latency_ms', 0)
        max_latency = max(avg_latency, orderbook_latency)

        latency_weight_orderflow = 1.0
        latency_weight_bos = 1.0

        # Enhanced latency filtering
        if max_latency > 800:
            latency_weight_orderflow = 0.0
            latency_weight_bos = 0.7
            self.logger.debug(f"{pair}: Extreme latency ({max_latency:.0f}ms), disabling orderflow completely")
        elif max_latency > Config.MAX_LATENCY_MS:
            latency_weight_orderflow = 0.3
            latency_weight_bos = 0.7
            self.logger.debug(f"{pair}: High latency ({max_latency:.0f}ms), cutting orderflow by 70%")

        # Calculate probabilities
        probabilities = self.probability_engine.calculate_probabilities(
            structure, vwap_data, atr_data, orderflow, session_phase, session_strength
        )

        # Apply latency weights
        component_scores = probabilities['component_scores']
        if max_latency > Config.MAX_LATENCY_MS:
            # Downweight orderflow
            orderflow_score = component_scores['orderflow']
            orderflow_score['long'] *= latency_weight_orderflow
            orderflow_score['short'] *= latency_weight_orderflow

            # Downweight BOS-based structure
            if structure.get('bos'):
                structure_score = component_scores['structure']
                structure_score['long'] *= latency_weight_bos
                structure_score['short'] *= latency_weight_bos

        long_prob = probabilities['long_probability']
        short_prob = probabilities['short_probability']

        # Get adaptive confidence threshold based on ATR regime
        adaptive_threshold = self._get_adaptive_confidence_threshold(atr_data['regime'])

        # Generate signal if confidence >= adaptive threshold
        if max(long_prob, short_prob) >= adaptive_threshold:
            direction = 'LONG' if long_prob > short_prob else 'SHORT'
            confidence = long_prob if direction == 'LONG' else short_prob

            # PRE-SIGNAL VALIDATION (now includes orderbook spread check)
            is_valid, reason = self.validator.validate(pair, candles, structure, vwap_data, orderflow, atr_data, direction, orderbook)
            if not is_valid:
                self.logger.debug(f"{pair}: Signal rejected - {reason}")
                return None

            levels = self.atr_engine.get_dynamic_levels(candles, direction)

            # Calculate risk meter
            risk_level = self._calculate_risk_level(confidence, max_latency, atr_data['regime'])

            signal = {
                'pair': pair,
                'direction': direction,
                'confidence_probability': confidence,
                'entry': levels['entry'],
                'tp1': levels['tp1'],
                'tp2': levels['tp2'],
                'tp3': levels['tp3'],
                'sl': levels['sl'],
                'structure_summary': self._summarize_structure(structure),
                'orderflow_summary': self._summarize_orderflow(orderflow),
                'vwap_summary': self._summarize_vwap(vwap_data),
                'volatility_regime': atr_data['regime'],
                'session_phase': session_phase,
                'reasons': self._generate_ranked_reasons(probabilities, direction),
                'validation_passed': is_valid,
                'validation_reason': reason,
                'risk_level': risk_level,
                'timestamp': candles[-1]['timestamp'],
                'latency_ms': max_latency,
                'raw_data': {
                    'structure': structure,
                    'vwap': vwap_data,
                    'atr': atr_data,
                    'orderflow': orderflow,
                    'probabilities': probabilities
                }
            }

            return signal

        return None

    def _calculate_risk_level(self, confidence: float, latency: float, volatility: str) -> str:
        """Calculate risk meter: 🌕 low, 🌓 medium, 🌑 high"""
        risk_score = 0

        # Confidence component
        if confidence >= 0.85:
            risk_score += 0
        elif confidence >= 0.75:
            risk_score += 1
        else:
            risk_score += 2

        # Latency component
        if latency > Config.MAX_LATENCY_MS:
            risk_score += 2
        elif latency > 400:
            risk_score += 1

        # Volatility component
        if volatility == 'HIGH':
            risk_score += 2
        elif volatility == 'ELEVATED':
            risk_score += 1

        if risk_score <= 1:
            return '🌕'  # Low risk
        elif risk_score <= 3:
            return '🌓'  # Medium risk
        else:
            return '🌑'  # High risk

    def _summarize_structure(self, structure: Dict) -> str:
        parts = [f"Trend: {structure.get('trend', 'N/A')}"]

        if structure.get('bos'):
            parts.append(f"BOS: {structure['bos']}")
        if structure.get('choch'):
            parts.append(f"CHoCH: {structure['choch']}")
        if structure.get('liquidity_grab'):
            parts.append(f"Liq Grab: {structure['liquidity_grab']['type']}")

        fvgs = structure.get('fvg', [])
        unmitigated = [f for f in fvgs if not f['mitigated']]
        if unmitigated:
            parts.append(f"{len(unmitigated)} FVG(s)")

        return " | ".join(parts)

    def _summarize_orderflow(self, orderflow: Dict) -> str:
        parts = []

        cvd = orderflow.get('cvd', {})
        if cvd:
            parts.append(f"CVD: {cvd.get('trend', 'N/A')}")

        imbalance = orderflow.get('imbalance', {})
        if imbalance:
            persistent = " (P)" if imbalance.get('persistent') else ""
            parts.append(f"Imb: {imbalance.get('direction', 'N/A')}{persistent}")

        if orderflow.get('stop_run'):
            parts.append(f"Stop Run: {orderflow['stop_run']}")

        aggression = orderflow.get('aggression', {})
        if aggression.get('detected'):
            parts.append(f"Aggression: {aggression['direction']}")

        return " | ".join(parts) if parts else "Neutral"

    def _summarize_vwap(self, vwap: Dict) -> str:
        return f"Position: {vwap.get('position', 'N/A')} | Slope: {vwap.get('slope_regime', 'N/A')} | Distance: {vwap.get('distance_pct', 0):.2f}%"

    def _generate_ranked_reasons(self, probabilities: Dict, direction: str) -> List[str]:
        """Generate reasons ranked by component contribution"""
        component_scores = probabilities['component_scores']

        contributions = []

        for component, scores in component_scores.items():
            score = scores[direction.lower()]
            weight = getattr(self.config, f'WEIGHT_{component.upper()}')
            contribution = score * weight
            contributions.append((component, contribution, score))

        contributions.sort(key=lambda x: x[1], reverse=True)

        reasons = []
        for component, contribution, score in contributions:
            if contribution > 0.05:
                reasons.append(f"{component.capitalize()}: {score:.2f} (weight: {contribution:.2f})")

        modifiers = probabilities['modifiers']
        vol_mod = modifiers['volatility'][direction.lower()]
        session_mod = modifiers['session_strength']

        if vol_mod != 1.0:
            reasons.append(f"Volatility modifier: {vol_mod:.2f}")
        if session_mod != 1.0:
            reasons.append(f"Session strength: {session_mod:.2f}")

        return reasons

# ==================== SIGNAL MANAGER ====================
class SignalManager:
    def __init__(self, telegram_token: str, config):
        self.bot = Bot(token=telegram_token)
        self.config = config
        self.last_signals: Dict[str, datetime] = {}
        self.chat_id: Optional[int] = None
        self.logger = setup_logger('SignalManager')

    async def initialize(self):
        try:
            updates = await self.bot.get_updates(limit=1, timeout=10)
            if updates and updates[0].message:
                self.chat_id = updates[0].message.chat.id
                self.logger.info(f"Chat ID detected: {self.chat_id}")
                return True
        except Exception as e:
            self.logger.error(f"Failed to initialize Telegram: {e}")
        return False

    def can_send_signal(self, pair: str) -> bool:
        if pair not in self.last_signals:
            return True

        cooldown = timedelta(minutes=self.config.SIGNAL_COOLDOWN_MINUTES)
        return datetime.now() - self.last_signals[pair] >= cooldown

    async def send_signal(self, signal: Dict) -> bool:
        if not self.chat_id:
            self.logger.warning("No chat ID available")
            return False

        pair = signal['pair']

        if not self.can_send_signal(pair):
            self.logger.debug(f"{pair}: Signal in cooldown")
            return False

        message = self._format_signal(signal)

        try:
            await self.bot.send_message(chat_id=self.chat_id, text=message, parse_mode='HTML')
            self.last_signals[pair] = datetime.now()
            self.logger.info(f"{pair}: Signal sent - {signal['direction']} @ {signal['entry']:.2f} (Confidence: {signal['confidence_probability']:.1%})")
            return True
        except TelegramError as e:
            self.logger.error(f"Failed to send signal: {e}")
            return False

    def _format_signal(self, signal: Dict) -> str:
        direction_emoji = "🟢" if signal['direction'] == 'LONG' else "🔴"

        confidence_pct = signal['confidence_probability'] * 100
        risk_meter = signal.get('risk_level', '🌓')

        message = f"""
{direction_emoji} <b>INSTITUTIONAL GRADE SIGNAL</b> {direction_emoji}

<b>Pair:</b> {signal['pair']}
<b>Direction:</b> {signal['direction']}
<b>Confidence:</b> {confidence_pct:.1f}%
<b>Risk Level:</b> {risk_meter}

📍 <b>ENTRY LEVELS</b>
<code>Entry:  {format_price(signal['entry'], 4)}</code>

🎯 <b>TAKE PROFIT (ATR-Based)</b>
<code>TP1:    {format_price(signal['tp1'], 4)}</code>
<code>TP2:    {format_price(signal['tp2'], 4)}</code>
<code>TP3:    {format_price(signal['tp3'], 4)}</code>

🛑 <b>STOP LOSS</b>
<code>SL:     {format_price(signal['sl'], 4)}</code>

📊 <b>MARKET ANALYSIS</b>
{signal['structure_summary']}

📈 <b>ORDERFLOW</b>
{signal['orderflow_summary']}

📉 <b>VWAP</b>
{signal['vwap_summary']}

⚡ <b>REGIME</b>
Volatility: {signal['volatility_regime']}
Session: {signal['session_phase']}

✅ <b>RANKED REASONS</b>
"""

        for i, reason in enumerate(signal.get('reasons', []), 1):
            message += f"{i}. {reason}\n"

        # AI reasoning summary
        message += f"\n🤖 <b>AI REASONING</b>\n"
        validation_reason = signal.get('validation_reason', 'All checks passed')
        message += f"Pre-validation: {validation_reason}\n"

        # Why this signal is safe
        message += f"\n🛡️ <b>SAFETY FACTORS</b>\n"
        message += f"• Signal debounced via orderflow confirmation\n"
        message += f"• Structure validated across last 3 candles\n"
        message += f"• Latency: {signal.get('latency_ms', 0):.0f}ms\n"

        message += f"\n⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}"

        return message

# ==================== MAIN BOT ====================
class ProfessionalScalpingBot:
    def __init__(self):
        self.config = Config()

        if not Config.TELEGRAM_BOT_TOKEN or Config.TELEGRAM_BOT_TOKEN == '':
            raise ValueError("❌ TELEGRAM_BOT_TOKEN not set! Add it in Secrets tab")

        self.ws_manager = WebSocketManager(Config.BINANCE_WS_BASE, Config.PAIRS)
        self.strategy = StrategyEngine(Config)
        self.signal_manager = SignalManager(Config.TELEGRAM_BOT_TOKEN, Config)
        self.running = False

    async def initialize(self):
        logger.info("=" * 70)
        logger.info("🚀 INSTITUTIONAL GRADE SCALPING BOT - HFT OPTIMIZED")
        logger.info("=" * 70)
        logger.info(f"📊 Monitoring: {len(Config.PAIRS)} pairs")
        logger.info(f"⚡ Optimizations:")
        logger.info(f"   • WebSocket heartbeat + stale detection")
        logger.info(f"   • Pre-signal validation layer")
        logger.info(f"   • Orderflow debounce ({Config.ORDERFLOW_DEBOUNCE_COUNT} confirmations)")
        logger.info(f"   • Depth persistence check ({Config.DEPTH_PERSIST_MS}ms)")
        logger.info(f"   • Iceberg dual confirmation")
        logger.info(f"   • EMA-smoothed modifiers")
        logger.info(f"   • L2 regularization ({Config.L2_REGULARIZATION})")
        logger.info(f"   • Latency-aware filtering (>{Config.MAX_LATENCY_MS}ms)")
        logger.info(f"   • News spike filtering ({Config.VOLATILITY_SPIKE_MULTIPLIER}x)")
        logger.info(f"   • Vectorized calculations")
        logger.info(f"✅ Minimum confidence threshold: {Config.CONFIDENCE_THRESHOLD:.0%}")
        logger.info("=" * 70)

        await self.signal_manager.initialize()

        for pair in Config.PAIRS:
            self.ws_manager.register_kline_callback(pair, self.on_candle)
            self.ws_manager.register_orderbook_callback(pair, self.on_orderbook)

        logger.info("✅ Bot initialized successfully")
        logger.info("⏳ Waiting for market data...")

    async def on_candle(self, pair: str, candle: dict):
        if not candle['is_closed']:
            return

        logger.debug(f"{pair}: Candle closed @ {candle['close']}")

        candles = self.ws_manager.get_recent_candles(pair, 100)
        orderbook = self.ws_manager.get_orderbook(pair)

        if not orderbook or len(candles) < 50:
            return

        try:
            signal = self.strategy.analyze(pair, candles, orderbook)

            if signal:
                logger.info(f"{pair}: Signal generated - {signal['direction']} (Confidence: {signal['confidence_probability']:.1%}, Risk: {signal['risk_level']})")
                await self.signal_manager.send_signal(signal)
        except Exception as e:
            logger.error(f"{pair}: Error in signal generation: {e}", exc_info=True)

    async def on_orderbook(self, pair: str, orderbook: dict):
        pass

    async def run(self):
        self.running = True

        try:
            await self.initialize()
            await self.ws_manager.start()

            logger.info("🟢 Bot running - HFT-grade institutional logic active...")

            while self.running:
                await asyncio.sleep(1)

        except KeyboardInterrupt:
            logger.info("Shutting down...")
        except Exception as e:
            logger.error(f"Fatal error: {e}", exc_info=True)
        finally:
            await self.shutdown()

    async def shutdown(self):
        logger.info("Shutting down bot...")
        self.running = False
        await self.ws_manager.stop()
        logger.info("Bot stopped successfully")

async def main():
    bot = ProfessionalScalpingBot()
    await bot.run()

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot terminated by user")
