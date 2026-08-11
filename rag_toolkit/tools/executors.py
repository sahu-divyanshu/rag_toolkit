"""
Fake tool implementations - no real weather/stock API involved, this is
about the tool-calling MECHANICS (Sections 1 and 3), not real data sources.
`fail_rate` lets the parallel-call demo actually produce partial failures
to exercise the three failure-handling strategies from the notes.
"""
import random

_FAKE_WEATHER = {
    "tokyo": {"temp_c": 18, "condition": "cloudy"},
    "london": {"temp_c": 14, "condition": "rainy"},
    "new york": {"temp_c": 22, "condition": "sunny"},
    "delhi": {"temp_c": 34, "condition": "hazy"},
    "singapore": {"temp_c": 29, "condition": "humid"},
}

_FAKE_STOCK = {
    "aapl": 227.5,
    "googl": 178.2,
    "msft": 412.8,
}


async def get_weather(location: str, unit: str = "celsius", fail_rate: float = 0.0) -> dict:
    if random.random() < fail_rate:
        raise RuntimeError(f"simulated transient failure fetching weather for {location}")
    key = location.strip().lower()
    data = _FAKE_WEATHER.get(key)
    if data is None:
        return {"error": f"no simulated data for '{location}'"}
    temp = data["temp_c"] if unit == "celsius" else data["temp_c"] * 9 / 5 + 32
    return {"location": location, "temperature": round(temp, 1), "unit": unit, "condition": data["condition"]}


async def get_stock_price(ticker: str, fail_rate: float = 0.0) -> dict:
    if random.random() < fail_rate:
        raise RuntimeError(f"simulated transient failure fetching price for {ticker}")
    price = _FAKE_STOCK.get(ticker.strip().lower())
    if price is None:
        return {"error": f"no simulated data for '{ticker}'"}
    return {"ticker": ticker.upper(), "price_usd": price}


TOOL_EXECUTORS = {
    "get_weather": get_weather,
    "get_stock_price": get_stock_price,
}
