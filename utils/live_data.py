"""
live_data.py

Hybrid Live Context Provider

Features
--------
✔ Uses real APIs when available
✔ Falls back to realistic simulation when APIs are unavailable
✔ Never breaks the prediction pipeline
✔ Compatible with recommendations.py without modification
"""

import os
import time
import random
import logging
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("astram.live_data")

DEFAULT_TIMEOUT_SEC = 4
CACHE_TTL_SEC = 300


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class WeatherContext:
    available: bool
    condition: Optional[str] = None
    rainfall_mm_last_hr: Optional[float] = None
    visibility_km: Optional[float] = None
    is_severe: bool = False
    source: str = "OpenWeather"
    error: Optional[str] = None


@dataclass
class TrafficContext:
    available: bool
    congestion_index: Optional[float] = None
    avg_speed_kmph: Optional[float] = None
    source: str = "TomTom"
    error: Optional[str] = None


@dataclass
class CCTVContext:
    available: bool
    estimated_crowd_density: Optional[str] = None
    cameras_reporting: int = 0
    source: str = "CCTV"
    error: Optional[str] = None
    note: str = ""


# ============================================================
# SIMPLE CACHE
# ============================================================

class _SimpleCache:

    def __init__(self):
        self._store = {}

    def get(self, key):

        item = self._store.get(key)

        if not item:
            return None

        value, expiry = item

        if time.time() > expiry:
            del self._store[key]
            return None

        return value

    def set(self, key, value, ttl=CACHE_TTL_SEC):
        self._store[key] = (
            value,
            time.time() + ttl
        )


_cache = _SimpleCache()


# ============================================================
# SIMULATION HELPERS
# ============================================================

def simulate_weather():

    weather = random.choices(
        ["Sunny", "Cloudy", "Rain", "Heavy Rain"],
        weights=[35, 30, 25, 10]
    )[0]

    rainfall = {
        "Sunny": 0,
        "Cloudy": 0,
        "Rain": 5,
        "Heavy Rain": 14
    }[weather]

    visibility = {
        "Sunny": 10,
        "Cloudy": 8,
        "Rain": 4,
        "Heavy Rain": 0.7
    }[weather]

    return WeatherContext(
        available=True,
        condition=weather,
        rainfall_mm_last_hr=rainfall,
        visibility_km=visibility,
        is_severe=weather == "Heavy Rain",
        source="Simulator"
    )


def simulate_traffic():

    hour = time.localtime().tm_hour

    if 7 <= hour <= 10:

        speed = random.randint(10, 25)

    elif 17 <= hour <= 20:

        speed = random.randint(8, 22)

    else:

        speed = random.randint(28, 60)

    congestion = round(max(0, 1 - speed / 60), 2)

    return TrafficContext(
        available=True,
        congestion_index=congestion,
        avg_speed_kmph=speed,
        source="Simulator"
    )


def simulate_cctv():

    density = random.choices(
        ["low", "medium", "high"],
        weights=[45, 40, 15]
    )[0]

    return CCTVContext(
        available=True,
        estimated_crowd_density=density,
        cameras_reporting=random.randint(6, 18),
        source="Simulator",
        note="Simulated CCTV analytics"
    )
# ============================================================
# WEATHER ADAPTER
# ============================================================

class WeatherAdapter:
    """
    Uses OpenWeatherMap if an API key is available.
    Otherwise automatically falls back to simulated weather.
    """

    BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

    def fetch(self, lat: float, lon: float) -> WeatherContext:

        api_key = os.environ.get("OPENWEATHER_API_KEY")

        # --------------------------------------------------------
        # No API Key -> Simulator
        # --------------------------------------------------------

        if not api_key:
            logger.info("[Weather] No API key found. Using simulator.")
            return simulate_weather()

        cache_key = f"weather:{round(lat,2)}:{round(lon,2)}"

        cached = _cache.get(cache_key)

        if cached:
            return cached

        try:

            response = requests.get(
                self.BASE_URL,
                params={
                    "lat": lat,
                    "lon": lon,
                    "appid": api_key,
                    "units": "metric"
                },
                timeout=DEFAULT_TIMEOUT_SEC
            )

            response.raise_for_status()

            data = response.json()

            rain_mm = data.get("rain", {}).get("1h", 0)

            visibility = data.get("visibility", 10000) / 1000

            weather = (data.get("weather") or [{}])[0].get(
                "main",
                "Unknown"
            )

            severe = (
                rain_mm > 7.5 or
                visibility < 1
            )

            ctx = WeatherContext(
                available=True,
                condition=weather,
                rainfall_mm_last_hr=rain_mm,
                visibility_km=visibility,
                is_severe=severe,
                source="OpenWeather"
            )

            _cache.set(cache_key, ctx)

            logger.info("[Weather] Live weather fetched successfully.")

            return ctx

        except Exception as e:

            logger.warning(
                f"[Weather] API unavailable ({e}). Falling back to simulator."
            )

            return simulate_weather()
        # ============================================================
# TRAFFIC ADAPTER
# ============================================================

class TrafficAdapter:
    """
    Uses TomTom Traffic Flow API if available.
    Otherwise falls back to simulated traffic conditions.
    """

    BASE_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

    def fetch(self, lat: float, lon: float) -> TrafficContext:

        api_key = os.environ.get("TOMTOM_API_KEY")

        # --------------------------------------------------------
        # No API Key -> Simulator
        # --------------------------------------------------------

        if not api_key:
            logger.info("[Traffic] No API key found. Using simulator.")
            return simulate_traffic()

        cache_key = f"traffic:{round(lat,3)}:{round(lon,3)}"

        cached = _cache.get(cache_key)

        if cached:
            return cached

        try:

            response = requests.get(
                self.BASE_URL,
                params={
                    "point": f"{lat},{lon}",
                    "key": api_key
                },
                timeout=DEFAULT_TIMEOUT_SEC
            )

            response.raise_for_status()

            data = response.json()

            segment = data.get("flowSegmentData", {})

            current_speed = segment.get("currentSpeed")
            free_speed = segment.get("freeFlowSpeed")

            congestion = None

            if current_speed is not None and free_speed:

                congestion = round(
                    max(0.0, 1 - current_speed / free_speed),
                    2
                )

            ctx = TrafficContext(
                available=True,
                congestion_index=congestion,
                avg_speed_kmph=current_speed,
                source="TomTom"
            )

            _cache.set(cache_key, ctx, ttl=120)

            logger.info("[Traffic] Live traffic fetched successfully.")

            return ctx

        except Exception as e:

            logger.warning(
                f"[Traffic] API unavailable ({e}). Falling back to simulator."
            )

            return simulate_traffic()
        # ============================================================
# CCTV ADAPTER
# ============================================================

class CCTVAdapter:
    """
    Uses a real CCTV gateway if configured.
    Otherwise simulates crowd density information.
    """

    def fetch(self, lat: float, lon: float) -> CCTVContext:

        gateway_url = os.environ.get("CCTV_GATEWAY_URL")

        # --------------------------------------------------------
        # No CCTV Gateway -> Simulator
        # --------------------------------------------------------

        if not gateway_url:
            logger.info("[CCTV] No gateway configured. Using simulator.")
            return simulate_cctv()

        try:

            response = requests.get(
                gateway_url,
                params={
                    "lat": lat,
                    "lon": lon
                },
                timeout=DEFAULT_TIMEOUT_SEC
            )

            response.raise_for_status()

            data = response.json()

            ctx = CCTVContext(
                available=True,
                estimated_crowd_density=data.get(
                    "crowd_density",
                    "medium"
                ),
                cameras_reporting=data.get(
                    "camera_count",
                    0
                ),
                source="City CCTV"
            )

            logger.info("[CCTV] Live CCTV data fetched successfully.")

            return ctx

        except Exception as e:

            logger.warning(
                f"[CCTV] Gateway unavailable ({e}). Falling back to simulator."
            )

            return simulate_cctv()


# ============================================================
# LIVE CONTEXT PROVIDER
# ============================================================

class LiveContextProvider:
    """
    Fetches weather, traffic and CCTV information.

    Each provider decides independently whether to use
    a real API or the simulator.

    The rest of the application never needs to know
    where the data came from.
    """

    def __init__(self):

        self.weather = WeatherAdapter()
        self.traffic = TrafficAdapter()
        self.cctv = CCTVAdapter()

    def get_context(self, lat: float, lon: float):

        weather = self.weather.fetch(lat, lon)

        traffic = self.traffic.fetch(lat, lon)

        cctv = self.cctv.fetch(lat, lon)

        available = (
            weather.available or
            traffic.available or
            cctv.available
        )

        return {

            "any_source_available": available,

            "weather": weather.__dict__,

            "traffic": traffic.__dict__,

            "cctv": cctv.__dict__

        }

# ============================================================
# LIVE CONTEXT → RECOMMENDATION ADJUSTMENT
# ============================================================

def severity_adjustment_from_live_context(live_context: dict) -> dict:
    """
    Converts live weather, traffic and CCTV information into
    explainable recommendation adjustments.

    This DOES NOT retrain or modify the ML model.

    Instead it intelligently adjusts the recommendation layer
    based on current conditions.
    """

    if not live_context:
        return {
            "manpower_bonus": 0,
            "escalate_severity": False,
            "reasons": ["Live context unavailable."]
        }

    reasons = []

    manpower_bonus = 0

    escalate = False

    # ---------------------------------------------------------
    # WEATHER
    # ---------------------------------------------------------

    weather = live_context.get("weather", {})

    if weather.get("available"):

        condition = weather.get("condition", "")

        rainfall = weather.get("rainfall_mm_last_hr", 0)

        visibility = weather.get("visibility_km", 10)

        if rainfall >= 10:

            manpower_bonus += 2

            escalate = True

            reasons.append(
                f"Heavy rainfall ({rainfall} mm/hr) detected."
            )

        elif rainfall >= 5:

            manpower_bonus += 1

            reasons.append(
                f"Moderate rainfall ({rainfall} mm/hr)."
            )

        if visibility < 1:

            manpower_bonus += 1

            escalate = True

            reasons.append(
                f"Poor visibility ({visibility} km)."
            )

        if condition == "Heavy Rain":

            reasons.append(
                "Road safety risk increased."
            )

    # ---------------------------------------------------------
    # TRAFFIC
    # ---------------------------------------------------------

    traffic = live_context.get("traffic", {})

    if traffic.get("available"):

        congestion = traffic.get("congestion_index")

        speed = traffic.get("avg_speed_kmph")

        if congestion is not None:

            if congestion >= 0.80:

                manpower_bonus += 2

                escalate = True

                reasons.append(
                    f"Severe congestion detected (Index {congestion})."
                )

            elif congestion >= 0.60:

                manpower_bonus += 1

                reasons.append(
                    f"Heavy traffic detected (Index {congestion})."
                )

        if speed is not None and speed < 15:

            manpower_bonus += 1

            reasons.append(
                f"Average traffic speed only {speed} km/h."
            )

    # ---------------------------------------------------------
    # CCTV
    # ---------------------------------------------------------

    cctv = live_context.get("cctv", {})

    if cctv.get("available"):

        density = cctv.get("estimated_crowd_density")

        cameras = cctv.get("cameras_reporting", 0)

        if density == "high":

            manpower_bonus += 2

            escalate = True

            reasons.append(
                "High crowd density detected from CCTV."
            )

        elif density == "medium":

            manpower_bonus += 1

            reasons.append(
                "Moderate crowd density detected."
            )

        if cameras > 15:

            reasons.append(
                f"{cameras} cameras currently reporting."
            )

    # ---------------------------------------------------------
    # FINAL
    # ---------------------------------------------------------

    if not reasons:

        reasons.append(
            "Live conditions are normal. No additional resources required."
        )

    return {

        "manpower_bonus": manpower_bonus,

        "escalate_severity": escalate,

        "reasons": reasons

    }
    