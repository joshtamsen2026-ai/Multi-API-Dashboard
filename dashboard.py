#!/usr/bin/env python3
"""
Pokémon Weather Report: a multi-API dashboard.

Gets the current weather for a city from Open-Meteo, uses it to choose a
weather-themed "Pokémon of the Day" from PokeAPI, and then combines the two:

  * the weather decides which Pokémon types are "boosted" today,
  * the Pokémon of the Day is drawn from one of those types (the same pick all
    day for a given city, unless the weather changes),
  * PokeAPI's type chart shows which of the Pokémon's weaknesses today's
    weather also boosts, and
  * the commentary compares the Pokémon's typing, size and weight with the
    conditions outside.

Each API is handled on its own, so if one is down the report still shows what
the other returned, along with a note saying what went wrong.

Requests made (5 or 6 in all, across 2 APIs):
  Open-Meteo  1. geocoding  city name -> latitude and longitude
              2. forecast   current conditions and today's high and low
  PokeAPI     3. type       every Pokémon of the chosen type, plus its type chart
              4. pokemon    stats, abilities, height and weight
              5. species    Pokédex entry and category (optional extra)
              6. type       the second type's chart, for dual-type Pokémon

Requirements:
  Python 3.10 or later; no third-party packages are needed.

Usage:
  python dashboard.py                         # weather for London
  python dashboard.py Tokyo
  python dashboard.py New York --reroll       # a random pick, not the daily one
  python dashboard.py --simulate-outage weather   # see the error handling
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import io
import json
import random
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
POKEAPI_URL = "https://pokeapi.co/api/v2"

# The .invalid top-level domain is reserved and never resolves, so pointing an
# API at it is a reliable way to simulate that API being down.
UNREACHABLE_URL = "https://api-is-down.invalid"

DEFAULT_CITY = "London"
TIMEOUT = 10  # seconds per public API request
WIDTH = 66  # characters per line of the report

WEATHER_SOURCE = "Open-Meteo"
POKEMON_SOURCE = "PokeAPI"

ALL_TYPES: tuple[str, ...] = (
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison",
    "ground", "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark",
    "steel", "fairy",
)

# PokeAPI gives alternate forms (Mega Evolutions, regional forms and so on)
# IDs from 10001 up. Leaving them out keeps the picks to the main Pokédex.
FIRST_ALT_FORM_ID = 10001

STAT_NAMES = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Sp. Atk",
    "special-defense": "Sp. Def",
    "speed": "Speed",
}
MAX_BASE_STAT = 255  # the highest base stat any Pokémon has
STAT_BAR_WIDTH = 24

# Thresholds for the weather commentary.
WINDY_KMH = 30  # wind at or above this counts as "windy"
FREEZING_C = 0
HOT_C = 28
LIGHT_KG = 10  # light enough to be blown about by strong wind
HEAVY_KG = 200  # heavy enough to shrug it off
LIKELY_RAIN_PCT = 60

# WMO weather interpretation codes, as returned by Open-Meteo.
WMO_DESCRIPTIONS = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Freezing fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Light freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Showers", 82: "Violent showers",
    85: "Light snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}


@dataclass(frozen=True)
class Endpoints:
    geocoding: str = GEOCODING_URL
    forecast: str = FORECAST_URL
    pokeapi: str = POKEAPI_URL


def endpoints_for(outage: str | None) -> Endpoints:
    """The real endpoints, with any API named in --simulate-outage broken."""
    weather_down = outage in ("weather", "both")
    pokemon_down = outage in ("pokemon", "both")
    return Endpoints(
        geocoding=UNREACHABLE_URL if weather_down else GEOCODING_URL,
        forecast=UNREACHABLE_URL if weather_down else FORECAST_URL,
        pokeapi=UNREACHABLE_URL if pokemon_down else POKEAPI_URL,
    )


# ---------------------------------------------------------------------------
# HTTP: one place where every request is made and every failure is caught
# ---------------------------------------------------------------------------


class APIError(Exception):
    """A request to one of the APIs failed. The message is fit to show users."""

    def __init__(self, source: str, message: str) -> None:
        super().__init__(f"{source}: {message}")
        self.source = source


class ApiClient:
    """Wraps one HTTP session and keeps a log of how each request went."""

    def __init__(self, endpoints: Endpoints) -> None:
        self.endpoints = endpoints
        self.log: list[tuple[str, bool]] = []  # (source, succeeded)

    def close(self) -> None:
        """Retained as a no-op so callers can always close the client."""

    def get_json(
        self, source: str, url: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            data = self._get_json(source, url, params)
        except APIError:
            self.log.append((source, False))
            raise
        self.log.append((source, True))
        return data

    def _get_json(
        self, source: str, url: str, params: dict[str, Any] | None
    ) -> dict[str, Any]:
        if params:
            url += ("&" if "?" in url else "?") + urlencode(params)
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "pokemon-weather-dashboard/1.0",
            },
        )
        try:
            with urlopen(request, timeout=TIMEOUT) as response:
                raw = response.read()
        except HTTPError as exc:
            raise APIError(source, describe_http_error(exc.code)) from None
        except http.client.HTTPException:
            raise APIError(source, "the server sent an incomplete or invalid response") from None
        except (TimeoutError, URLError) as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, TimeoutError):
                raise APIError(source, "the request timed out") from None
            raise APIError(
                source, "couldn't connect (the service may be down, or you're offline)"
            ) from None
        except OSError as exc:
            if isinstance(exc, TimeoutError):
                raise APIError(source, "the request timed out") from None
            raise APIError(source, "couldn't read the response") from None

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise APIError(source, "sent back something that isn't JSON") from None
        if not isinstance(data, dict):
            raise APIError(source, "sent back data in an unexpected format")
        return data


def describe_http_error(status: int) -> str:
    if status == 404:
        return "the item asked for wasn't found (HTTP 404)"
    if status == 429:
        return "too many requests, try again in a minute (HTTP 429)"
    if status >= 500:
        return f"the server is having problems (HTTP {status})"
    return f"the request was refused (HTTP {status})"


@contextmanager
def expect_format(source: str, what: str) -> Iterator[None]:
    """Turn a surprise in the shape of a response into an APIError."""
    try:
        yield
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise APIError(source, f"sent {what} in an unexpected format") from exc


# ---------------------------------------------------------------------------
# API 1: Open-Meteo (weather)
# ---------------------------------------------------------------------------


@dataclass
class Weather:
    city: str  # e.g. "London"
    place: str  # e.g. "London, England, United Kingdom"
    code: int  # WMO weather code
    description: str
    is_day: bool
    temperature: float  # °C
    feels_like: float  # °C
    humidity: int  # %
    wind_speed: float  # km/h
    high: float | None  # °C
    low: float | None  # °C
    rain_chance: int | None  # %
    observed_at: dt.datetime | None  # local time at the place


def get_weather(api: ApiClient, city: str) -> Weather:
    # Request 1: geocoding turns the city name into coordinates.
    geo = api.get_json(
        WEATHER_SOURCE,
        api.endpoints.geocoding,
        {"name": city, "count": 1, "language": "en", "format": "json"},
    )
    with expect_format(WEATHER_SOURCE, "location data"):
        matches = geo.get("results") or []
        if not matches:
            raise APIError(WEATHER_SOURCE, f"couldn't find a place called {city!r}")
        match = matches[0]
        latitude, longitude = float(match["latitude"]), float(match["longitude"])
        city_name = str(match["name"])
        name_parts = (city_name, match.get("admin1"), match.get("country"))
        # dict.fromkeys drops repeats such as "Tokyo, Tokyo, Japan".
        place = ", ".join(dict.fromkeys(part for part in name_parts if part))

    # Request 2: the forecast for those coordinates.
    forecast = api.get_json(
        WEATHER_SOURCE,
        api.endpoints.forecast,
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "is_day,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 1,
        },
    )
    with expect_format(WEATHER_SOURCE, "weather data"):
        now = forecast["current"]
        today = forecast.get("daily") or {}
        code = int(now["weather_code"])
        rain_chance = todays(today, "precipitation_probability_max")
        return Weather(
            city=city_name,
            place=place,
            code=code,
            description=WMO_DESCRIPTIONS.get(code, f"Weather code {code}"),
            is_day=bool(now["is_day"]),
            temperature=float(now["temperature_2m"]),
            feels_like=float(now["apparent_temperature"]),
            humidity=int(now["relative_humidity_2m"]),
            wind_speed=float(now["wind_speed_10m"]),
            high=todays(today, "temperature_2m_max"),
            low=todays(today, "temperature_2m_min"),
            rain_chance=None if rain_chance is None else round(rain_chance),
            observed_at=parse_local_time(now.get("time")),
        )


def todays(daily: dict[str, Any], key: str) -> float | None:
    """Today's value from one of Open-Meteo's daily series, or None if it's missing."""
    values = daily.get(key) or [None]
    return None if values[0] is None else float(values[0])


def parse_local_time(value: Any) -> dt.datetime | None:
    """Open-Meteo's local time, such as "2026-12-08T05:30" (None if it's unusable)."""
    try:
        return dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Combining the two: weather -> boosted Pokémon types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Theme:
    name: str
    boosted: tuple[str, ...]  # Pokémon types this weather powers up
    line: str  # commentary; {pokemon} and {city} are filled in


STORMY = Theme("Stormy", ("electric", "water", "dragon"),
               "Thunder over {city}! {pokemon} is crackling with static.")
SNOWY = Theme("Snowy", ("ice", "steel"),
              "Snow and ice in {city}, and {pokemon} feels right at home.")
RAINY = Theme("Rainy", ("water", "bug"),
              "Rain over {city}, so {pokemon} is out making a splash.")
FOGGY = Theme("Foggy", ("ghost", "dark"),
              "Fog has rolled into {city}. Is that {pokemon} drifting through it?")
WINDY = Theme("Windy", ("flying", "dragon", "psychic"),
              "Strong winds over {city}, and {pokemon} is riding the gusts.")
CLOUDY = Theme("Cloudy", ("fairy", "fighting", "poison"),
               "Grey skies over {city}, but {pokemon} is bringing the energy.")
PARTLY_CLOUDY = Theme("Partly cloudy", ("normal", "rock"),
                      "Sun and clouds in {city}: an easygoing day for {pokemon}.")
SUNNY = Theme("Sunny", ("fire", "grass", "ground"),
              "Sunshine in {city}! {pokemon} is soaking up the rays.")
CLEAR_NIGHT = Theme("Clear night", ("dark", "psychic", "ghost"),
                    "A clear night over {city}: {pokemon} comes out after dark.")
MYSTERY = Theme("Unknown", (),
                "No weather report today, so {pokemon} is a mystery pick!")


def theme_for(weather: Weather) -> Theme:
    code = weather.code
    if code >= 95:
        return STORMY
    if code in (56, 57, 66, 67) or 71 <= code <= 77 or code in (85, 86):
        return SNOWY
    if 51 <= code <= 65 or 80 <= code <= 82:
        return RAINY
    if code in (45, 48):
        return FOGGY
    if weather.wind_speed >= WINDY_KMH:
        return WINDY
    if code == 3:
        return CLOUDY
    if code == 2:
        return PARTLY_CLOUDY
    return SUNNY if weather.is_day else CLEAR_NIGHT


# ---------------------------------------------------------------------------
# API 2: PokeAPI (Pokémon)
# ---------------------------------------------------------------------------


@dataclass
class Pokemon:
    id: int
    name: str  # display name, e.g. "Mr. Mime"
    species: str  # PokeAPI's name for the species, used to look it up
    types: list[str]
    height_m: float
    weight_kg: float
    abilities: list[str]
    stats: dict[str, int]  # display name -> base stat
    genus: str | None = None  # e.g. "Bubble Jet Pokémon"
    entry: str | None = None  # Pokédex entry


def get_type_chart(api: ApiClient, type_name: str) -> dict[str, Any]:
    """A type's Pokémon list and damage relations (its row of the type chart)."""
    return api.get_json(POKEMON_SOURCE, f"{api.endpoints.pokeapi}/type/{type_name}")


def pick_name(type_chart: dict[str, Any], rng: random.Random) -> str:
    with expect_format(POKEMON_SOURCE, "type data"):
        names: list[str] = sorted(  # sorted, so the daily pick doesn't depend on API order
            entry["pokemon"]["name"]
            for entry in type_chart["pokemon"]
            if resource_id(entry["pokemon"]["url"]) < FIRST_ALT_FORM_ID
        )
    if not names:
        raise APIError(POKEMON_SOURCE, "listed no Pokémon for today's type")
    return rng.choice(names)


def resource_id(url: str) -> int:
    """PokeAPI URLs end in the resource's ID: .../pokemon/25/ -> 25."""
    return int(url.rstrip("/").rsplit("/", 1)[-1])


def get_pokemon(api: ApiClient, name: str) -> Pokemon:
    data = api.get_json(POKEMON_SOURCE, f"{api.endpoints.pokeapi}/pokemon/{name}")
    with expect_format(POKEMON_SOURCE, "Pokémon data"):
        return Pokemon(
            id=int(data["id"]),
            name=pretty(data["species"]["name"]),
            species=data["species"]["name"],
            types=[t["type"]["name"] for t in sorted(data["types"], key=lambda t: t["slot"])],
            height_m=data["height"] / 10,  # PokeAPI gives decimetres
            weight_kg=data["weight"] / 10,  # and hectograms
            abilities=[
                pretty(a["ability"]["name"]) + (" (hidden)" if a["is_hidden"] else "")
                for a in data["abilities"]
            ],
            stats={
                STAT_NAMES.get(s["stat"]["name"], pretty(s["stat"]["name"])): int(s["base_stat"])
                for s in data["stats"]
            },
        )


def add_species_details(api: ApiClient, pokemon: Pokemon) -> None:
    """Add the Pokédex category and entry, and the official name ("Mr. Mime")."""
    species = api.get_json(
        POKEMON_SOURCE, f"{api.endpoints.pokeapi}/pokemon-species/{pokemon.species}"
    )
    with expect_format(POKEMON_SOURCE, "Pokédex data"):
        pokemon.name = in_english(species.get("names") or [], "name") or pokemon.name
        pokemon.genus = in_english(species["genera"], "genus")
        entries = [
            e["flavor_text"]
            for e in species["flavor_text_entries"]
            if e["language"]["name"] == "en"
        ]
        if entries:
            # The newest entry; old ones contain line breaks and form feeds.
            pokemon.entry = " ".join(entries[-1].split())


def in_english(translations: list[dict[str, Any]], key: str) -> str | None:
    """The English text from a list of PokeAPI translations, if there is one."""
    return next(
        (str(t[key]) for t in translations if t["language"]["name"] == "en"), None
    )


def damage_taken(type_charts: list[dict[str, Any]]) -> dict[str, float]:
    """How much damage each attacking type does to a Pokémon with these types."""
    multipliers = dict.fromkeys(ALL_TYPES, 1.0)
    factors = (("double_damage_from", 2.0), ("half_damage_from", 0.5), ("no_damage_from", 0.0))
    with expect_format(POKEMON_SOURCE, "type chart data"):
        for chart in type_charts:
            for relation, factor in factors:
                for attacker in chart["damage_relations"][relation]:
                    if attacker["name"] in multipliers:
                        multipliers[attacker["name"]] *= factor
    return multipliers


def pretty(api_name: str) -> str:
    """'special-attack' -> 'Special Attack', 'mr-mime' -> 'Mr Mime'."""
    return " ".join(part.capitalize() for part in api_name.split("-"))


# ---------------------------------------------------------------------------
# Building the report: each step fails on its own without stopping the rest
# ---------------------------------------------------------------------------


@dataclass
class Report:
    city: str
    daily: bool  # True for the Pokémon of the Day, False for a random pick
    weather: Weather | None = None
    weather_error: str | None = None
    theme: Theme = MYSTERY
    pokemon: Pokemon | None = None
    pokemon_error: str | None = None
    multipliers: dict[str, float] | None = None
    notes: list[str] = field(default_factory=list)


def build_report(api: ApiClient, city: str, rng: random.Random, daily: bool) -> Report:
    report = Report(city=city, daily=daily)

    # Step 1, Open-Meteo. If it fails, carry on without a weather theme.
    try:
        report.weather = get_weather(api, city)
        report.theme = theme_for(report.weather)
    except APIError as exc:
        report.weather_error = str(exc)

    # Step 2, PokeAPI: a type the weather boosts, then a Pokémon of that type.
    # With no weather data, any type can come up.
    chosen_type = rng.choice(report.theme.boosted or ALL_TYPES)
    try:
        charts = {chosen_type: get_type_chart(api, chosen_type)}
        pokemon = get_pokemon(api, pick_name(charts[chosen_type], rng))
    except APIError as exc:
        report.pokemon_error = str(exc)
        return report
    report.pokemon = pokemon

    # Step 3, extras. Nice to have, and the report stands without them.
    try:
        add_species_details(api, pokemon)
    except APIError as exc:
        report.notes.append(f"Pokédex entry unavailable. {exc}")
    try:
        for type_name in pokemon.types:
            if type_name not in charts:
                charts[type_name] = get_type_chart(api, type_name)
        report.multipliers = damage_taken([charts[t] for t in pokemon.types])
    except APIError as exc:
        report.notes.append(f"Type match-up unavailable. {exc}")

    return report


def commentary(report: Report, pokemon: Pokemon) -> list[str]:
    """Remarks that compare the Pokémon with the weather outside."""
    weather = report.weather
    city = weather.city if weather else ""
    lines = [report.theme.line.format(pokemon=pokemon.name, city=city)]
    if weather is not None:
        remarks = (
            temperature_remark(pokemon, weather.temperature),
            wind_remark(pokemon, weather.wind_speed),
            rain_remark(pokemon, weather.rain_chance, report.theme),
        )
        lines += [remark for remark in remarks if remark]
    return lines


def temperature_remark(pokemon: Pokemon, temp: float) -> str | None:
    name, types = pokemon.name, pokemon.types
    if temp <= FREEZING_C:
        if "fire" in types:
            return f"At {celsius(temp, 0)}, {name} is the warmest friend in town."
        if "ice" not in types:
            return f"It's {celsius(temp, 0)} out there. {name} could use a scarf."
    elif temp >= HOT_C:
        if "ice" in types:
            return f"{celsius(temp, 0)} is a meltdown waiting to happen for {name}."
        if "fire" not in types:
            return f"It's {celsius(temp, 0)}, so keep {name} in the shade and hydrated."
    return None


def wind_remark(pokemon: Pokemon, wind_speed: float) -> str | None:
    if wind_speed < WINDY_KMH:
        return None
    if pokemon.weight_kg < LIGHT_KG:
        return (
            f"At just {pokemon.weight_kg:g} kg, {pokemon.name} had better hold on "
            f"tight in {wind_speed:.0f} km/h winds."
        )
    if pokemon.weight_kg >= HEAVY_KG:
        return (
            f"At {pokemon.weight_kg:g} kg, {pokemon.name} isn't going anywhere, "
            f"{wind_speed:.0f} km/h winds or not."
        )
    return None


def rain_remark(pokemon: Pokemon, rain_chance: int | None, theme: Theme) -> str | None:
    dry_now = theme not in (RAINY, STORMY, SNOWY)
    if dry_now and (rain_chance or 0) >= LIKELY_RAIN_PCT and "water" not in pokemon.types:
        return (
            f"Rain or snow is {rain_chance}% likely later, "
            f"so pack an umbrella for {pokemon.name}."
        )
    return None


# ---------------------------------------------------------------------------
# Printing the report
# ---------------------------------------------------------------------------


def banner(title: str, subtitle: str) -> list[str]:
    inner = WIDTH - 2
    return [
        "╔" + "═" * inner + "╗",
        "║" + title.center(inner) + "║",
        "║" + subtitle.center(inner) + "║",
        "╚" + "═" * inner + "╝",
    ]


def heading(title: str) -> list[str]:
    return ["", f" {title}", " " + "─" * (WIDTH - 2)]


def row(label: str, value: str) -> list[str]:
    prefix = f"   {label:<12}"
    return textwrap.wrap(
        value, WIDTH, initial_indent=prefix, subsequent_indent=" " * len(prefix)
    )


def paragraph(text: str, indent: str = "   ", hang: str | None = None) -> list[str]:
    hang = indent if hang is None else hang
    return textwrap.wrap(text, WIDTH, initial_indent=indent, subsequent_indent=hang)


def warning(text: str) -> list[str]:
    return paragraph(text, indent="   ! ", hang="     ")


def join_types(types: list[str] | tuple[str, ...]) -> str:
    names = [t.capitalize() for t in types]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def celsius(value: float, digits: int = 1) -> str:
    """A temperature such as "7.0 °C". Adding 0.0 turns "-0.0" into "0.0"."""
    return f"{round(value, digits) + 0.0:.{digits}f} °C"


def long_date(day: dt.date) -> str:
    """A date written out in full, such as "Monday 7 December 2026"."""
    return f"{day:%A} {day.day} {day:%B %Y}"


def render_weather(report: Report) -> list[str]:
    weather = report.weather
    if weather is None:
        lines = heading(f"WEATHER · {report.city}")
        lines += warning(f"Weather unavailable. {report.weather_error}")
        if report.pokemon:
            lines += paragraph("Without it, the Pokémon below is picked from every type.")
        return lines

    lines = heading(f"WEATHER · {weather.place}")
    if weather.observed_at is not None:
        local = weather.observed_at
        lines += row("Local time", f"{local:%H:%M}, {long_date(local)}")
    lines += row(
        "Now",
        f"{weather.description}, {celsius(weather.temperature)} "
        f"(feels like {celsius(weather.feels_like)})",
    )
    today = []
    if weather.high is not None and weather.low is not None:
        today.append(f"High {celsius(weather.high)}, low {celsius(weather.low)}")
    if weather.rain_chance is not None:
        today.append(f"{weather.rain_chance}% chance of rain or snow")
    if today:
        lines += row("Today", ". ".join(today))
    lines += row("Humidity", f"{weather.humidity}%")
    lines += row("Wind", f"{weather.wind_speed:.0f} km/h")
    lines += row(
        "Boosts",
        f"{join_types(report.theme.boosted)} types ({report.theme.name.lower()} weather)",
    )
    return lines


def render_pokemon(report: Report) -> list[str]:
    title = "POKÉMON OF THE DAY" if report.daily else "RANDOM POKÉMON"
    pokemon = report.pokemon
    if pokemon is None:
        lines = heading(title)
        lines += warning(f"Pokémon unavailable. {report.pokemon_error}")
        if report.weather:
            lines += paragraph(
                f"Today's {report.theme.name.lower()} weather favours "
                f"{join_types(report.theme.boosted)} types. Try again once PokeAPI is back."
            )
        return lines

    lines = heading(f"{title} · #{pokemon.id:04d} {pokemon.name}")
    if pokemon.genus:
        lines += row("Category", pokemon.genus)
    lines += row("Type", " / ".join(t.capitalize() for t in pokemon.types))
    lines += row("Size", f"{pokemon.height_m:.1f} m, {pokemon.weight_kg:.1f} kg")
    lines += row("Abilities", ", ".join(pokemon.abilities))
    lines.append("")
    for stat, value in pokemon.stats.items():
        filled = round(min(value, MAX_BASE_STAT) / MAX_BASE_STAT * STAT_BAR_WIDTH)
        bar = "█" * filled + "░" * (STAT_BAR_WIDTH - filled)
        lines.append(f"   {stat:<9}{value:>4}  {bar}")
    lines.append(f"   {'Total':<9}{sum(pokemon.stats.values()):>4}")
    if pokemon.entry:
        lines.append("")
        lines += paragraph(f"“{pokemon.entry}”")
    return lines


def render_matchup(report: Report) -> list[str]:
    pokemon = report.pokemon
    if pokemon is None:
        return []

    lines = heading("WEATHER MATCH-UP")
    if report.weather is None:
        lines += row("Boosted", "Unknown, as there's no weather data")
    else:
        boosted = [t for t in pokemon.types if t in report.theme.boosted]
        verdict = f"Yes, its {join_types(boosted)} typing is powered up today" if boosted else "No"
        lines += row("Boosted", verdict)
    if report.multipliers:
        lines += render_type_chart(report, pokemon, report.multipliers)

    lines.append("")
    for remark in commentary(report, pokemon):
        lines += paragraph(remark, indent="   » ", hang="     ")
    return lines


def render_type_chart(
    report: Report, pokemon: Pokemon, multipliers: dict[str, float]
) -> list[str]:
    """Weaknesses, resistances and immunities, and any weakness the weather boosts."""
    weak = sorted(
        ((t, m) for t, m in multipliers.items() if m > 1),
        key=lambda pair: (-pair[1], pair[0]),
    )
    resists = sorted(t for t, m in multipliers.items() if 0 < m < 1)
    immune = sorted(t for t, m in multipliers.items() if m == 0)
    lines = row("Weak to", ", ".join(f"{t.capitalize()} ×{m:g}" for t, m in weak) or "Nothing")
    if resists:
        lines += row("Resists", ", ".join(t.capitalize() for t in resists))
    if immune:
        lines += row("Immune to", ", ".join(t.capitalize() for t in immune))
    if report.weather is None:
        return lines

    threats = [t for t, _ in weak if t in report.theme.boosted]
    if threats:
        note = (
            f"{join_types(threats)} attacks are boosted today too, "
            f"and {pokemon.name} is weak to them!"
        )
    else:
        note = f"All clear. Today's weather boosts none of {pokemon.name}'s weaknesses."
    return lines + row("Watch out", note)


def render_footer(report: Report, log: list[tuple[str, bool]]) -> list[str]:
    lines = ["", " " + "─" * (WIDTH - 2)]
    for note in report.notes:
        lines += warning(note)
    tally: dict[str, list[int]] = {}
    for source, ok in log:
        counts = tally.setdefault(source, [0, 0])
        counts[0] += ok
        counts[1] += 1
    summary = " · ".join(f"{src} {ok}/{total} ok" for src, (ok, total) in tally.items())
    lines += paragraph(f"Requests: {summary}", indent=" ")
    lines.append(" Data from open-meteo.com and pokeapi.co")
    return lines


def render(report: Report, log: list[tuple[str, bool]], today: dt.date) -> str:
    lines = banner("POKÉMON WEATHER REPORT", long_date(today))
    lines += render_weather(report)
    lines += render_pokemon(report)
    lines += render_matchup(report)
    lines += render_footer(report, log)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pick a weather-themed Pokémon of the Day for a city "
        "(Open-Meteo + PokeAPI)."
    )
    parser.add_argument(
        "city", nargs="*", help=f"city to get the weather for (default: {DEFAULT_CITY})"
    )
    parser.add_argument(
        "--reroll", action="store_true",
        help="pick a random Pokémon instead of the Pokémon of the Day",
    )
    parser.add_argument(
        "--simulate-outage", choices=("weather", "pokemon", "both"),
        help="point an API at an address that doesn't exist, to see how the report copes",
    )
    return parser.parse_args(argv)


def use_utf8_output() -> None:
    """Make sure the box and bar characters print, even on older Windows consoles."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    args = parse_args(argv)

    city = " ".join(args.city).strip() or DEFAULT_CITY
    today = dt.date.today()
    # Seeding with the date and city gives everyone the same pick all day.
    seed = None if args.reroll else f"{today.isoformat()}|{city.casefold()}"
    rng = random.Random(seed)

    api = ApiClient(endpoints_for(args.simulate_outage))
    try:
        report = build_report(api, city, rng, daily=not args.reroll)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    finally:
        api.close()
    print(render(report, api.log, today))

    # Fail only if neither API gave us anything to show.
    return 0 if report.weather or report.pokemon else 1


if __name__ == "__main__":
    sys.exit(main())
