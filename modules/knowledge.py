"""Knowledge module — the outside world, through free open APIs.

  • Wikipedia REST API      — encyclopedic summaries
  • DuckDuckGo Instant API  — quick answers
  • Open-Meteo              — weather + geocoding, no API key required

Network fetching and payload parsing are separate functions so the
parsers stay unit-testable offline. Stable resources (wiki summaries,
geocoding) are LRU-cached; live weather is always fetched fresh.
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache

from .base import Module, ModuleStatus

TIMEOUT = 6
USER_AGENT = "JARVIS/2.0 (educational project)"

# WMO weather interpretation codes used by Open-Meteo
WMO_CODES = {
    0: "clear skies", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow",
    80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "a thunderstorm", 96: "a thunderstorm with hail",
    99: "a severe thunderstorm with hail",
}


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode())


@lru_cache(maxsize=256)
def _fetch_json_cached(url: str) -> dict:
    """For immutable-ish resources only; exceptions are never cached."""
    return _fetch_json(url)


def parse_wiki_payload(payload: dict) -> str | None:
    extract = payload.get("extract", "").strip()
    return extract or None


def parse_ddg_payload(payload: dict) -> str | None:
    for key in ("AbstractText", "Answer", "Definition"):
        value = payload.get(key, "")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_weather_payload(city: str, payload: dict) -> str:
    current = payload.get("current", {})
    temp = current.get("temperature_2m")
    wind = current.get("wind_speed_10m")
    code = current.get("weather_code")
    if not isinstance(temp, (int, float)):
        return f"Weather telemetry for {city} appears corrupted, sir."
    sky = WMO_CODES.get(code, "indeterminate conditions")
    report = f"Currently {temp:.0f}°C with {sky} in {city}, sir."
    if isinstance(wind, (int, float)):
        report += f" Winds at {wind:.0f} km/h."
    return report


class KnowledgeModule(Module):
    name = "knowledge"
    description = "wikipedia + duckduckgo + open-meteo (all keyless)"

    def lookup(self, topic: str) -> str:
        topic = topic.strip()
        if not topic:
            return "Look up what precisely, sir?"

        try:
            # safe="" so "AC/DC" encodes its slash instead of nesting the path
            wiki_url = (
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(topic, safe="")
            )
            summary = parse_wiki_payload(_fetch_json_cached(wiki_url))
            if summary:
                return f"{summary}\n  — Wikipedia, sir."
        except (urllib.error.URLError, OSError, ValueError):
            pass

        try:
            ddg_url = (
                "https://api.duckduckgo.com/?format=json&no_html=1&q="
                + urllib.parse.quote(topic)
            )
            answer = parse_ddg_payload(_fetch_json_cached(ddg_url))
            if answer:
                return f"{answer}\n  — DuckDuckGo, sir."
        except (urllib.error.URLError, OSError, ValueError):
            pass

        return (
            f"The archives yield nothing on {topic!r}, sir — either the "
            "network is down or the topic is more obscure than usual."
        )

    def weather(self, city: str) -> str:
        city = city.strip()
        if not city:
            return "Weather for which city, sir?"
        try:
            geo = _fetch_json_cached(
                "https://geocoding-api.open-meteo.com/v1/search?count=1&name="
                + urllib.parse.quote(city)
            )
            places = geo.get("results") or []
            if not places:
                return f"No city called {city!r} in the atlas, sir."
            place = places[0]
            forecast = _fetch_json(  # live conditions: never cached
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={place['latitude']}&longitude={place['longitude']}"
                "&current=temperature_2m,weather_code,wind_speed_10m"
            )
            label = place.get("name", city)
            country = place.get("country", "")
            where = f"{label}, {country}" if country else label
            return parse_weather_payload(where, forecast)
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
            return "The meteorological uplink is unreachable, sir."

    def status(self) -> ModuleStatus:
        return ModuleStatus(self.name, True, "open APIs, no keys required")
