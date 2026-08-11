"""
Section 2 of the notes: schema design. WEAK_* schemas reproduce the exact
failure modes called out - vague description, no guidance on required vs
optional, no enum where one would help. GOOD_* schemas fix each one. Run
`cli.py schema-demo` to see the same prompt produce different tool-call
behavior against each pair.
"""

WEAK_GET_WEATHER = {
    "name": "get_weather",
    "description": "Get weather",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "unit": {"type": "string"},  # no enum - model can invent "kelvin", "K", "Fahrenheit", etc.
        },
        "required": [],  # location isn't even required - model may omit it and hallucinate a city
    },
}

GOOD_GET_WEATHER = {
    "name": "get_weather",
    "description": (
        "Get the current weather for a specific city. Use only when the user is asking "
        "about present-day weather conditions for a named location. Do not use this for "
        "weather forecasts (multi-day predictions) or historical weather data - those are "
        "not supported by this tool."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name, e.g. 'Tokyo' or 'San Francisco, CA'.",
            },
            "unit": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],  # rule 3: enum is the cheapest reliability primitive
                "description": "Temperature unit. Defaults to celsius if not specified.",
            },
        },
        "required": ["location"],  # rule 2: location is genuinely required, and now says so
    },
}

WEAK_SEARCH_PRODUCTS = {
    "name": "search_products",
    "description": "search for products",  # rule 1 violation: no semantics, no boundaries
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "category": {"type": "string"},  # free text - model will invent category names
        },
        "required": ["query"],
    },
}

GOOD_SEARCH_PRODUCTS = {
    "name": "search_products",
    "description": (
        "Search for products by name, category, or SKU. Use only when the user is "
        "explicitly looking to find or filter catalog items. Do not use for pricing "
        "questions or stock checks - those have other dedicated tools."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Free-text search term, e.g. product name or SKU."},
            "category": {
                "type": "string",
                "enum": ["electronics", "clothing", "home", "toys", "books"],
                "description": "Optional. Restrict results to this category.",
            },
        },
        "required": ["query"],
    },
}
