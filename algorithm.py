"""Round 5 trading algorithm.

The strategy is mostly a relative-value book trader. Each tick it turns the
raw order books into small `Snapshot` objects, estimates fair values from
same-family models, updates compact regime filters in `traderData`, then
places only the orders that fit both the exchange position limits and stricter
internal caps.

This file is intentionally self-contained for the IMC upload environment. The
research system generated and tested many variants, but the live trader keeps
only the final model tables, risk gates, and order-construction logic it needs
at runtime.
"""

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, Trade, TradingState


# State layout in traderData:
#   v    schema version
#   last last timestamp processed
#   p    per-product regime filters
#   f    per-family regime filters
STATE_VERSION = 8

# These Round 4 constants are intentionally left in place because some
# research harnesses import this live file when checking old hidden-fill tests.
OFFICIAL_HIDDEN_4500_PAIR_QTY_RATIO = 52.0 / 66.0
OFFICIAL_HIDDEN_4500_PAIR_FILL_PROB = 49.0 / 54.0
DEEP_TAKER_PROBE_TOTAL_LIMIT = 4
LEGACY_INTERNAL_LIMITS_FOR_RESEARCH_TESTS = {"VEV_4000": 18, "VEV_4500": 16}

# ROBOT_DISHES gets its own very small sleeve. It has a different timing window
# and a much wider required edge than the generic relative-value products.
ROBOT_DISHES = "ROBOT_DISHES"
ROBOT_DISHES_CAP = 2
ROBOT_DISHES_MIN_EDGE = 563.965
ROBOT_DISHES_EXIT_EDGE = 6.0
ROBOT_DISHES_ENTRY_END = 80000
ROBOT_DISHES_FLATTEN_AFTER = 70000

# Thin, cap-one sleeves. They trade only when the family factor and short-term
# regime line up, and stay flat in the opening 100k window when inventory is
# zero.
LATE_ACCEL_TARGETS = ("TRANSLATOR_VOID_BLUE", "PANEL_2X2", "SLEEP_POD_COTTON", "ROBOT_VACUUMING")

# Round 5 product universe. Every product has an exchange limit of 10, but only
# a subset below is enabled by our internal caps.
ROUND5_PRODUCTS = (
    "GALAXY_SOUNDS_DARK_MATTER",
    "GALAXY_SOUNDS_BLACK_HOLES",
    "GALAXY_SOUNDS_PLANETARY_RINGS",
    "GALAXY_SOUNDS_SOLAR_WINDS",
    "GALAXY_SOUNDS_SOLAR_FLAMES",
    "SLEEP_POD_SUEDE",
    "SLEEP_POD_LAMB_WOOL",
    "SLEEP_POD_POLYESTER",
    "SLEEP_POD_NYLON",
    "SLEEP_POD_COTTON",
    "MICROCHIP_CIRCLE",
    "MICROCHIP_OVAL",
    "MICROCHIP_SQUARE",
    "MICROCHIP_RECTANGLE",
    "MICROCHIP_TRIANGLE",
    "PEBBLES_XS",
    "PEBBLES_S",
    "PEBBLES_M",
    "PEBBLES_L",
    "PEBBLES_XL",
    "ROBOT_VACUUMING",
    "ROBOT_MOPPING",
    "ROBOT_DISHES",
    "ROBOT_LAUNDRY",
    "ROBOT_IRONING",
    "UV_VISOR_YELLOW",
    "UV_VISOR_AMBER",
    "UV_VISOR_ORANGE",
    "UV_VISOR_RED",
    "UV_VISOR_MAGENTA",
    "TRANSLATOR_SPACE_GRAY",
    "TRANSLATOR_ASTRO_BLACK",
    "TRANSLATOR_ECLIPSE_CHARCOAL",
    "TRANSLATOR_GRAPHITE_MIST",
    "TRANSLATOR_VOID_BLUE",
    "PANEL_1X2",
    "PANEL_2X2",
    "PANEL_1X4",
    "PANEL_2X4",
    "PANEL_4X4",
    "OXYGEN_SHAKE_MORNING_BREATH",
    "OXYGEN_SHAKE_EVENING_BREATH",
    "OXYGEN_SHAKE_MINT",
    "OXYGEN_SHAKE_CHOCOLATE",
    "OXYGEN_SHAKE_GARLIC",
    "SNACKPACK_CHOCOLATE",
    "SNACKPACK_VANILLA",
    "SNACKPACK_PISTACHIO",
    "SNACKPACK_STRAWBERRY",
    "SNACKPACK_RASPBERRY",
)
POSITION_LIMITS = {product: 10 for product in ROUND5_PRODUCTS}

# Families matter because most fair values are estimated against siblings:
# e.g. PEBBLES_XL is priced from the other Pebbles, not from an absolute level.
FAMILY_GROUPS = {
    "GALAXY_SOUNDS": (
        "GALAXY_SOUNDS_DARK_MATTER",
        "GALAXY_SOUNDS_BLACK_HOLES",
        "GALAXY_SOUNDS_PLANETARY_RINGS",
        "GALAXY_SOUNDS_SOLAR_WINDS",
        "GALAXY_SOUNDS_SOLAR_FLAMES",
    ),
    "SLEEP_POD": (
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    ),
    "MICROCHIP": (
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_SQUARE",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_TRIANGLE",
    ),
    "PEBBLES": ("PEBBLES_XS", "PEBBLES_S", "PEBBLES_M", "PEBBLES_L", "PEBBLES_XL"),
    "ROBOT": ("ROBOT_VACUUMING", "ROBOT_MOPPING", "ROBOT_DISHES", "ROBOT_LAUNDRY", "ROBOT_IRONING"),
    "UV_VISOR": ("UV_VISOR_YELLOW", "UV_VISOR_AMBER", "UV_VISOR_ORANGE", "UV_VISOR_RED", "UV_VISOR_MAGENTA"),
    "TRANSLATOR": (
        "TRANSLATOR_SPACE_GRAY",
        "TRANSLATOR_ASTRO_BLACK",
        "TRANSLATOR_ECLIPSE_CHARCOAL",
        "TRANSLATOR_GRAPHITE_MIST",
        "TRANSLATOR_VOID_BLUE",
    ),
    "PANEL": ("PANEL_1X2", "PANEL_2X2", "PANEL_1X4", "PANEL_2X4", "PANEL_4X4"),
    "OXYGEN_SHAKE": (
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    ),
    "SNACKPACK": (
        "SNACKPACK_CHOCOLATE",
        "SNACKPACK_VANILLA",
        "SNACKPACK_PISTACHIO",
        "SNACKPACK_STRAWBERRY",
        "SNACKPACK_RASPBERRY",
    ),
}
PRODUCT_FAMILY = {product: family for family, products in FAMILY_GROUPS.items() for product in products}

# Internal caps are the real risk switchboard for model-driven products. A
# product omitted here is flat in `model_orders`; `PEBBLES_M` is the one
# intentional exception, handled as a separate cap-one lagger sleeve below.
INTERNAL_CAPS = {
    "PEBBLES_XL": 10,
    "MICROCHIP_RECTANGLE": 10,
    "SLEEP_POD_POLYESTER": 10,
    "SLEEP_POD_LAMB_WOOL": 10,
    "GALAXY_SOUNDS_SOLAR_FLAMES": 10,
    ROBOT_DISHES: ROBOT_DISHES_CAP,
    "ROBOT_IRONING": 10,
    "OXYGEN_SHAKE_MINT": 10,
    "UV_VISOR_MAGENTA": 10,
    "OXYGEN_SHAKE_EVENING_BREATH": 10,
    "SNACKPACK_RASPBERRY": 10,
    "TRANSLATOR_VOID_BLUE": 1,
    "PANEL_2X2": 1,
    "SLEEP_POD_COTTON": 1,
    "ROBOT_VACUUMING": 1,
}

# Portfolio profile:
#
# The research stack scored both short official-test horizons and the longer
# full-live horizon. This public version keeps the full-live flatten schedule
# while using the stricter official-short cap table as a hygiene layer. In
# practice that means the broader model can still run late in the session, but
# products that failed short-horizon scrutiny stay disabled or tiny.
OFFICIAL_SHORT_CAPS = dict(INTERNAL_CAPS)
OFFICIAL_SHORT_CAPS["OXYGEN_SHAKE_MINT"] = 0
PORTFOLIO_PROFILE = "FULL_LIVE"
ROUND5_OFFICIAL_SHORT_HORIZON = 99900
ROUND5_FULL_LIVE_HORIZON = 999900
FLATTEN_AFTER = 990000
PROFILE_FLATTEN_AFTER = {"FULL_LIVE": FLATTEN_AFTER, "OFFICIAL_SHORT": 99900}
PROFILE_CAPS = {"FULL_LIVE": OFFICIAL_SHORT_CAPS, "OFFICIAL_SHORT": OFFICIAL_SHORT_CAPS}

ORDER_SIZE = 2
DP_MAX_ORDER_SIZE = 4
STRONG_SIGNAL_EDGE_MULT = 1.70
STRONG_SIGNAL_MAX_SPREAD = 8.0
MODEL_EDGE_MULT = 0.90
MIN_EDGE = 6.0
EXIT_EDGE_FRACTION = 0.20
DEFAULT_FACTOR_BLEND = 0.10
FACTOR_BLEND_BY_PRODUCT = {ROBOT_DISHES: 0.0, "ROBOT_IRONING": 0.16, "OXYGEN_SHAKE_EVENING_BREATH": 0.16}
SPECIAL_OFI_PRODUCTS = {"ROBOT_IRONING", "OXYGEN_SHAKE_EVENING_BREATH"}
GENERAL_OFI_OPPOSING_LIMIT = 0.35
SPECIAL_OFI_OPPOSING_LIMIT = 0.10
GENERAL_FACTOR_Z_LIMIT = 2.75
SPECIAL_FACTOR_Z_LIMIT = 1.90
COUNTERPARTY_MIN_NAMED_TRADES = 3
COUNTERPARTY_MIN_NAMED_SHARE = 0.60
PASSIVE_HIDDEN_TAKER_PROOF: Dict[str, Dict[str, float]] = {}
REGIME_FILTER_CLIP = 8.0
REGIME_INNOVATION_CLIP = 6.0
REGIME_POSITION_Q = 0.045
REGIME_VELOCITY_Q = 0.018
REGIME_VELOCITY_DECAY = 0.78
REGIME_MIN_VARIANCE = 0.06
REGIME_MEASUREMENT_VAR_MIN = 0.45
REGIME_MEASUREMENT_VAR_MAX = 4.50
REGIME_STATE_FIELDS = 8

# Same-family residual models refit on ROUND_5 day 2/3 wall-mid/deep-book
# inputs. The coefficients are not hand-picked trading rules; they are the
# compact runtime form of a research loop that repeatedly fit, replayed, and
# rejected variants until the surviving sleeves had acceptable holdout behavior.
# Tuple shape is:
#   residual_sd, intercept, {sibling_product: coefficient}
# Products with `(1.0, 0.0, {})` are factor-only sleeves handled by
# `family_factor_fair`.
FAIR_MODELS: Dict[str, Tuple[float, float, Dict[str, float]]] = {
    "PEBBLES_XL": (
        0.520,
        50000.072,
        {
            "PEBBLES_XS": -1.000003,
            "PEBBLES_S": -0.999998,
            "PEBBLES_M": -1.000006,
            "PEBBLES_L": -1.000001,
        },
    ),
    "MICROCHIP_RECTANGLE": (
        272.705,
        8767.420,
        {
            "MICROCHIP_CIRCLE": 0.269627,
            "MICROCHIP_OVAL": 0.249683,
            "MICROCHIP_SQUARE": -0.283224,
            "MICROCHIP_TRIANGLE": -0.086634,
        },
    ),
    "SLEEP_POD_POLYESTER": (
        329.883,
        4433.791,
        {
            "SLEEP_POD_SUEDE": 0.467658,
            "SLEEP_POD_LAMB_WOOL": -0.090478,
            "SLEEP_POD_NYLON": -0.392269,
            "SLEEP_POD_COTTON": 0.577565,
        },
    ),
    "SLEEP_POD_LAMB_WOOL": (
        376.501,
        6850.247,
        {
            "SLEEP_POD_SUEDE": -0.006272,
            "SLEEP_POD_POLYESTER": -0.117856,
            "SLEEP_POD_NYLON": 0.479476,
            "SLEEP_POD_COTTON": 0.062356,
        },
    ),
    "GALAXY_SOUNDS_SOLAR_FLAMES": (
        435.150,
        10884.313,
        {
            "GALAXY_SOUNDS_DARK_MATTER": 0.134136,
            "GALAXY_SOUNDS_BLACK_HOLES": 0.237016,
            "GALAXY_SOUNDS_PLANETARY_RINGS": -0.094028,
            "GALAXY_SOUNDS_SOLAR_WINDS": -0.259997,
        },
    ),
    "ROBOT_IRONING": (
        317.507,
        22568.725,
        {
            "ROBOT_VACUUMING": 0.097205,
            "ROBOT_MOPPING": -0.700413,
            "ROBOT_DISHES": -0.059010,
            "ROBOT_LAUNDRY": -0.610862,
        },
    ),
    ROBOT_DISHES: (
        331.74421265572175,
        17333.478009091417,
        {
            "ROBOT_VACUUMING": -0.42388005118453087,
            "ROBOT_MOPPING": -0.21716253128910232,
            "ROBOT_LAUNDRY": -0.06824048545902267,
            "ROBOT_IRONING": -0.06444436347901283,
        },
    ),
    "OXYGEN_SHAKE_MINT": (
        265.517,
        8589.011,
        {
            "OXYGEN_SHAKE_MORNING_BREATH": -0.029849,
            "OXYGEN_SHAKE_EVENING_BREATH": 0.070383,
            "OXYGEN_SHAKE_CHOCOLATE": -0.047227,
            "OXYGEN_SHAKE_GARLIC": 0.138933,
        },
    ),
    "UV_VISOR_MAGENTA": (
        208.602,
        18274.111,
        {
            "UV_VISOR_YELLOW": 0.166311,
            "UV_VISOR_AMBER": -0.489618,
            "UV_VISOR_ORANGE": 0.065264,
            "UV_VISOR_RED": -0.540492,
        },
    ),
    "OXYGEN_SHAKE_EVENING_BREATH": (
        279.712,
        20234.233,
        {
            "OXYGEN_SHAKE_MORNING_BREATH": -0.349367,
            "OXYGEN_SHAKE_MINT": 0.078110,
            "OXYGEN_SHAKE_CHOCOLATE": -0.177353,
            "OXYGEN_SHAKE_GARLIC": -0.577062,
        },
    ),
    "SNACKPACK_RASPBERRY": (
        83.351,
        31473.678,
        {
            "SNACKPACK_CHOCOLATE": -0.552530,
            "SNACKPACK_VANILLA": -0.544399,
            "SNACKPACK_PISTACHIO": -0.696967,
            "SNACKPACK_STRAWBERRY": -0.356173,
        },
    ),
    "TRANSLATOR_VOID_BLUE": (1.0, 0.0, {}),
    "PANEL_2X2": (1.0, 0.0, {}),
    "SLEEP_POD_COTTON": (1.0, 0.0, {}),
    "ROBOT_VACUUMING": (1.0, 0.0, {}),
}

# First principal-component style family factors. These serve two purposes:
# thin sleeves use the factor directly when a full residual model would be too
# brittle, and broader residual models can blend in a little family pressure so
# they do not trade against the whole complex. The `models` entry maps each
# product to beta and residual standard deviation against the family score.
FAMILY_PCA = {
    "GALAXY_SOUNDS": {
        "products": FAMILY_GROUPS["GALAXY_SOUNDS"],
        "means": {
            "GALAXY_SOUNDS_DARK_MATTER": 10266.940,
            "GALAXY_SOUNDS_BLACK_HOLES": 10894.192,
            "GALAXY_SOUNDS_PLANETARY_RINGS": 10814.271,
            "GALAXY_SOUNDS_SOLAR_WINDS": 10188.225,
            "GALAXY_SOUNDS_SOLAR_FLAMES": 11177.826,
        },
        "weights": {
            "GALAXY_SOUNDS_DARK_MATTER": 0.21145676,
            "GALAXY_SOUNDS_BLACK_HOLES": 0.31338931,
            "GALAXY_SOUNDS_PLANETARY_RINGS": 0.91573998,
            "GALAXY_SOUNDS_SOLAR_WINDS": 0.13401857,
            "GALAXY_SOUNDS_SOLAR_FLAMES": -0.02307583,
        },
        "models": {
            "GALAXY_SOUNDS_DARK_MATTER": (0.21145676, 256.160),
            "GALAXY_SOUNDS_BLACK_HOLES": (0.31338931, 404.639),
            "GALAXY_SOUNDS_PLANETARY_RINGS": (0.91573998, 159.176),
            "GALAXY_SOUNDS_SOLAR_WINDS": (0.13401857, 434.468),
            "GALAXY_SOUNDS_SOLAR_FLAMES": (-0.02307583, 477.628),
        },
    },
    "SLEEP_POD": {
        "products": FAMILY_GROUPS["SLEEP_POD"],
        "means": {
            "SLEEP_POD_SUEDE": 11077.058,
            "SLEEP_POD_LAMB_WOOL": 10622.602,
            "SLEEP_POD_POLYESTER": 11356.075,
            "SLEEP_POD_NYLON": 9367.800,
            "SLEEP_POD_COTTON": 11042.587,
        },
        "weights": {
            "SLEEP_POD_SUEDE": 0.69250563,
            "SLEEP_POD_LAMB_WOOL": -0.11747771,
            "SLEEP_POD_POLYESTER": 0.61478985,
            "SLEEP_POD_NYLON": -0.10838759,
            "SLEEP_POD_COTTON": 0.34193642,
        },
        "models": {
            "SLEEP_POD_SUEDE": (0.69250563, 270.945),
            "SLEEP_POD_LAMB_WOOL": (-0.11747771, 401.879),
            "SLEEP_POD_POLYESTER": (0.61478985, 226.269),
            "SLEEP_POD_NYLON": (-0.10838759, 297.733),
            "SLEEP_POD_COTTON": (0.34193642, 310.512),
        },
    },
    "MICROCHIP": {
        "products": FAMILY_GROUPS["MICROCHIP"],
        "means": {
            "MICROCHIP_CIRCLE": 9044.049,
            "MICROCHIP_OVAL": 9155.085,
            "MICROCHIP_SQUARE": 12926.357,
            "MICROCHIP_RECTANGLE": 8945.117,
            "MICROCHIP_TRIANGLE": 10222.794,
        },
        "weights": {
            "MICROCHIP_CIRCLE": -0.09295922,
            "MICROCHIP_OVAL": -0.32924306,
            "MICROCHIP_SQUARE": 0.86851229,
            "MICROCHIP_RECTANGLE": -0.35863571,
            "MICROCHIP_TRIANGLE": -0.00494214,
        },
        "models": {
            "MICROCHIP_CIRCLE": (-0.09295922, 208.324),
            "MICROCHIP_OVAL": (-0.32924306, 335.809),
            "MICROCHIP_SQUARE": (0.86851229, 182.502),
            "MICROCHIP_RECTANGLE": (-0.35863571, 248.805),
            "MICROCHIP_TRIANGLE": (-0.00494214, 316.160),
        },
    },
    "PEBBLES": {
        "products": FAMILY_GROUPS["PEBBLES"],
        "means": {
            "PEBBLES_XS": 8078.918,
            "PEBBLES_S": 9424.008,
            "PEBBLES_M": 9958.980,
            "PEBBLES_L": 10032.143,
            "PEBBLES_XL": 12505.943,
        },
        "weights": {
            "PEBBLES_XS": -0.64051584,
            "PEBBLES_S": -0.17828283,
            "PEBBLES_M": 0.08351478,
            "PEBBLES_L": -0.00696252,
            "PEBBLES_XL": 0.74224760,
        },
        "models": {
            "PEBBLES_XS": (-0.64051584, 481.615),
            "PEBBLES_S": (-0.17828283, 281.527),
            "PEBBLES_M": (0.08351478, 598.514),
            "PEBBLES_L": (-0.00696252, 501.805),
            "PEBBLES_XL": (0.74224760, 457.600),
        },
    },
    "ROBOT": {
        "products": FAMILY_GROUPS["ROBOT"],
        "means": {
            "ROBOT_VACUUMING": 9436.099,
            "ROBOT_MOPPING": 10775.296,
            "ROBOT_DISHES": 9708.414,
            "ROBOT_LAUNDRY": 10219.117,
            "ROBOT_IRONING": 9123.430,
        },
        "weights": {
            "ROBOT_VACUUMING": 0.37069591,
            "ROBOT_MOPPING": -0.74664631,
            "ROBOT_DISHES": -0.04487640,
            "ROBOT_LAUNDRY": 0.15000356,
            "ROBOT_IRONING": 0.52970640,
        },
        "models": {
            "ROBOT_VACUUMING": (0.37069591, 282.922),
            "ROBOT_MOPPING": (-0.74664631, 169.804),
            "ROBOT_DISHES": (-0.04487640, 359.287),
            "ROBOT_LAUNDRY": (0.15000356, 239.203),
            "ROBOT_IRONING": (0.52970640, 269.844),
        },
    },
    "UV_VISOR": {
        "products": FAMILY_GROUPS["UV_VISOR"],
        "means": {
            "UV_VISOR_YELLOW": 11099.624,
            "UV_VISOR_AMBER": 8425.061,
            "UV_VISOR_ORANGE": 10225.572,
            "UV_VISOR_RED": 10700.877,
            "UV_VISOR_MAGENTA": 10878.666,
        },
        "weights": {
            "UV_VISOR_YELLOW": 0.42989577,
            "UV_VISOR_AMBER": -0.70906440,
            "UV_VISOR_ORANGE": 0.24785179,
            "UV_VISOR_RED": -0.08000660,
            "UV_VISOR_MAGENTA": 0.49455610,
        },
        "models": {
            "UV_VISOR_YELLOW": (0.42989577, 343.792),
            "UV_VISOR_AMBER": (-0.70906440, 165.147),
            "UV_VISOR_ORANGE": (0.24785179, 335.740),
            "UV_VISOR_RED": (-0.08000660, 276.349),
            "UV_VISOR_MAGENTA": (0.49455610, 191.319),
        },
    },
    "TRANSLATOR": {
        "products": FAMILY_GROUPS["TRANSLATOR"],
        "means": {
            "TRANSLATOR_SPACE_GRAY": 9659.644,
            "TRANSLATOR_ASTRO_BLACK": 9481.993,
            "TRANSLATOR_ECLIPSE_CHARCOAL": 9824.057,
            "TRANSLATOR_GRAPHITE_MIST": 9882.732,
            "TRANSLATOR_VOID_BLUE": 10668.714,
        },
        "weights": {
            "TRANSLATOR_SPACE_GRAY": -0.10508068,
            "TRANSLATOR_ASTRO_BLACK": -0.58877415,
            "TRANSLATOR_ECLIPSE_CHARCOAL": 0.35571444,
            "TRANSLATOR_GRAPHITE_MIST": -0.01232441,
            "TRANSLATOR_VOID_BLUE": 0.71806573,
        },
        "models": {
            "TRANSLATOR_SPACE_GRAY": (-0.10508068, 323.814),
            "TRANSLATOR_ASTRO_BLACK": (-0.58877415, 297.971),
            "TRANSLATOR_ECLIPSE_CHARCOAL": (0.35571444, 297.107),
            "TRANSLATOR_GRAPHITE_MIST": (-0.01232441, 334.508),
            "TRANSLATOR_VOID_BLUE": (0.71806573, 162.800),
        },
    },
    "PANEL": {
        "products": FAMILY_GROUPS["PANEL"],
        "means": {
            "PANEL_1X2": 8756.270,
            "PANEL_2X2": 9986.985,
            "PANEL_1X4": 9827.484,
            "PANEL_2X4": 10960.239,
            "PANEL_4X4": 9794.086,
        },
        "weights": {
            "PANEL_1X2": 0.71324298,
            "PANEL_2X2": -0.36817439,
            "PANEL_1X4": 0.11943624,
            "PANEL_2X4": -0.43472515,
            "PANEL_4X4": 0.39048827,
        },
        "models": {
            "PANEL_1X2": (0.71324298, 231.254),
            "PANEL_2X2": (-0.36817439, 269.547),
            "PANEL_1X4": (0.11943624, 667.122),
            "PANEL_2X4": (-0.43472515, 324.655),
            "PANEL_4X4": (0.39048827, 208.679),
        },
    },
    "OXYGEN_SHAKE": {
        "products": FAMILY_GROUPS["OXYGEN_SHAKE"],
        "means": {
            "OXYGEN_SHAKE_MORNING_BREATH": 10247.698,
            "OXYGEN_SHAKE_EVENING_BREATH": 9194.427,
            "OXYGEN_SHAKE_MINT": 10079.493,
            "OXYGEN_SHAKE_CHOCOLATE": 9299.700,
            "OXYGEN_SHAKE_GARLIC": 11433.049,
        },
        "weights": {
            "OXYGEN_SHAKE_MORNING_BREATH": 0.66180862,
            "OXYGEN_SHAKE_EVENING_BREATH": 0.16996898,
            "OXYGEN_SHAKE_MINT": -0.12695673,
            "OXYGEN_SHAKE_CHOCOLATE": 0.11680745,
            "OXYGEN_SHAKE_GARLIC": -0.70947720,
        },
        "models": {
            "OXYGEN_SHAKE_MORNING_BREATH": (0.66180862, 426.207),
            "OXYGEN_SHAKE_EVENING_BREATH": (0.16996898, 421.322),
            "OXYGEN_SHAKE_MINT": (-0.12695673, 263.133),
            "OXYGEN_SHAKE_CHOCOLATE": (0.11680745, 240.201),
            "OXYGEN_SHAKE_GARLIC": (-0.70947720, 312.667),
        },
    },
    "SNACKPACK": {
        "products": FAMILY_GROUPS["SNACKPACK"],
        "means": {
            "SNACKPACK_CHOCOLATE": 9930.786,
            "SNACKPACK_VANILLA": 10045.193,
            "SNACKPACK_PISTACHIO": 9571.507,
            "SNACKPACK_STRAWBERRY": 10544.993,
            "SNACKPACK_RASPBERRY": 10091.165,
        },
        "weights": {
            "SNACKPACK_CHOCOLATE": -0.13181776,
            "SNACKPACK_VANILLA": 0.02025406,
            "SNACKPACK_PISTACHIO": -0.15154814,
            "SNACKPACK_STRAWBERRY": 0.96150173,
            "SNACKPACK_RASPBERRY": -0.18644418,
        },
        "models": {
            "SNACKPACK_CHOCOLATE": (-0.13181776, 142.185),
            "SNACKPACK_VANILLA": (0.02025406, 157.490),
            "SNACKPACK_PISTACHIO": (-0.15154814, 157.923),
            "SNACKPACK_STRAWBERRY": (0.96150173, 27.458),
            "SNACKPACK_RASPBERRY": (-0.18644418, 148.173),
        },
    },
}


class Snapshot:
    """Small normalized view of one order book.

    The IMC datamodel stores sell volumes as negative numbers. `Snapshot`
    keeps bid and ask volumes positive, stores both top-of-book and deeper
    weighted mids, and carries a lightweight order-flow imbalance score.
    """

    def __init__(
        self,
        best_bid: Optional[int],
        best_ask: Optional[int],
        bid_volume: int,
        ask_volume: int,
        mid: float,
        spread: float,
        bid_levels: Optional[List[Tuple[int, int]]] = None,
        ask_levels: Optional[List[Tuple[int, int]]] = None,
        wall_mid: Optional[float] = None,
        fair_mid: Optional[float] = None,
        ofi: float = 0.0,
    ) -> None:
        self.best_bid = best_bid
        self.best_ask = best_ask
        self.bid_volume = bid_volume
        self.ask_volume = ask_volume
        self.mid = mid
        self.spread = spread
        self.bid_levels = list(bid_levels) if bid_levels is not None else self._single_level(best_bid, bid_volume)
        self.ask_levels = list(ask_levels) if ask_levels is not None else self._single_level(best_ask, ask_volume)
        self.wall_mid = mid if wall_mid is None else wall_mid
        self.fair_mid = self.wall_mid if fair_mid is None else fair_mid
        self.ofi = ofi

    def _single_level(self, price: Optional[int], volume: int) -> List[Tuple[int, int]]:
        """Build a one-level book when callers only have top-of-book data."""
        if price is None or volume <= 0:
            return []
        return [(int(price), int(volume))]


class RegimeSignal:
    """Filtered view of the current product or family regime.

    `latent_z` is the current normalized residual, `velocity_z` says whether it
    is still moving, and the three probabilities are a rough mean-revert,
    trend, and shock mix. Order sizing and entry thresholds use these fields.
    """

    def __init__(
        self,
        latent_z: float = 0.0,
        velocity_z: float = 0.0,
        innovation_z: float = 0.0,
        mean_revert: float = 1.0,
        trend: float = 0.0,
        shock: float = 0.0,
    ) -> None:
        self.latent_z = latent_z
        self.velocity_z = velocity_z
        self.innovation_z = innovation_z
        self.mean_revert = mean_revert
        self.trend = trend
        self.shock = shock


class Trader:
    """IMC entry point.

    The exchange creates this class and calls `run` every tick. Everything in
    here is stateless except the JSON string returned as `traderData`.
    """

    def bid(self) -> int:
        """Round 2 market-access hook; unused for Round 5."""
        return 0

    def blank_state(self) -> Dict[str, Any]:
        """Return an empty, versioned traderData payload.

        IMC may restart containers between ticks, so this string is the only
        state the strategy can rely on. The schema stays small on purpose.
        """
        return {"v": STATE_VERSION, "last": -1, "p": {}, "f": {}}

    def load_state(self, trader_data: str) -> Dict[str, Any]:
        """Load traderData defensively.

        Bad JSON, old schema versions, or malformed filter values are ignored
        so a corrupted payload cannot crash the live algorithm.
        """
        if not trader_data:
            return self.blank_state()
        try:
            loaded = json.loads(trader_data)
        except Exception:
            return self.blank_state()
        if not isinstance(loaded, dict) or loaded.get("v") != STATE_VERSION:
            return self.blank_state()
        last = loaded.get("last", -1)
        if not isinstance(last, int):
            last = -1
        return {
            "v": STATE_VERSION,
            "last": last,
            "p": self.load_filter_map(loaded.get("p")),
            "f": self.load_filter_map(loaded.get("f")),
        }

    def load_filter_map(self, raw: Any) -> Dict[str, List[float]]:
        """Validate persisted regime filters from traderData."""
        if not isinstance(raw, dict):
            return {}
        loaded: Dict[str, List[float]] = {}
        for key, values in raw.items():
            if not isinstance(key, str) or not isinstance(values, list) or len(values) < REGIME_STATE_FIELDS:
                continue
            clean: List[float] = []
            for value in values[:REGIME_STATE_FIELDS]:
                try:
                    number = float(value)
                except Exception:
                    clean = []
                    break
                if not math.isfinite(number):
                    clean = []
                    break
                clean.append(number)
            if len(clean) == REGIME_STATE_FIELDS:
                loaded[key] = clean
        return loaded

    def compact_filter_map(self, raw: Any) -> Dict[str, List[float]]:
        """Round regime filters before serializing to keep traderData small."""
        if not isinstance(raw, dict):
            return {}
        compact: Dict[str, List[float]] = {}
        for key, values in raw.items():
            if not isinstance(key, str) or not isinstance(values, list) or len(values) < REGIME_STATE_FIELDS:
                continue
            rounded: List[float] = []
            for value in values[:REGIME_STATE_FIELDS]:
                number = float(value)
                if not math.isfinite(number):
                    rounded = []
                    break
                rounded.append(round(number, 4))
            if len(rounded) == REGIME_STATE_FIELDS:
                compact[key] = rounded
        return compact

    def dump_state(self, state: Dict[str, Any]) -> str:
        """Serialize only the non-empty state fields the next tick needs."""
        payload: Dict[str, Any] = {"v": STATE_VERSION, "last": int(state.get("last", -1))}
        product_filters = self.compact_filter_map(state.get("p"))
        family_filters = self.compact_filter_map(state.get("f"))
        if product_filters:
            payload["p"] = product_filters
        if family_filters:
            payload["f"] = family_filters
        return json.dumps(payload, separators=(",", ":"), allow_nan=False)

    def clamp(self, value: float, low: float, high: float) -> float:
        """Bound a numeric value without pulling in numpy or helpers."""
        return max(low, min(high, value))

    def active_caps(self) -> Dict[str, int]:
        """Return the cap table for the selected portfolio profile."""
        return PROFILE_CAPS.get(PORTFOLIO_PROFILE, INTERNAL_CAPS)

    def flatten_after(self) -> int:
        """Timestamp after which the main book should stop opening risk."""
        return int(PROFILE_FLATTEN_AFTER.get(PORTFOLIO_PROFILE, FLATTEN_AFTER))

    def weighted_price(self, levels: List[Tuple[int, int]]) -> Optional[float]:
        """Volume-weighted price over a list of positive-volume book levels."""
        volume = sum(max(0, int(size)) for _, size in levels)
        if volume <= 0:
            return None
        return sum(float(price) * max(0, int(size)) for price, size in levels) / volume

    def build_snapshot(self, depth: OrderDepth) -> Optional[Snapshot]:
        """Convert an exchange `OrderDepth` into the normalized book view."""
        bid_levels = sorted(
            ((int(price), max(0, int(volume))) for price, volume in depth.buy_orders.items()),
            reverse=True,
        )
        ask_levels = sorted(
            ((int(price), max(0, -int(volume))) for price, volume in depth.sell_orders.items()),
        )
        bid_levels = [(price, volume) for price, volume in bid_levels if price > 0 and volume > 0]
        ask_levels = [(price, volume) for price, volume in ask_levels if price > 0 and volume > 0]
        if not bid_levels or not ask_levels:
            return None
        best_bid, bid_volume = bid_levels[0]
        best_ask, ask_volume = ask_levels[0]
        if best_bid <= 0 or best_ask <= 0:
            return None
        mid = 0.5 * (best_bid + best_ask)
        bid_wall = self.weighted_price(bid_levels)
        ask_wall = self.weighted_price(ask_levels)
        wall_mid = mid if bid_wall is None or ask_wall is None else 0.5 * (bid_wall + ask_wall)
        top_total = bid_volume + ask_volume
        top_imbalance = (bid_volume - ask_volume) / top_total if top_total > 0 else 0.0
        bid_depth = sum(volume for _, volume in bid_levels)
        ask_depth = sum(volume for _, volume in ask_levels)
        deep_total = bid_depth + ask_depth
        deep_imbalance = (bid_depth - ask_depth) / deep_total if deep_total > 0 else 0.0
        # Blend top-book pressure with full visible depth. It is deliberately
        # simple because this runs for every product on every tick.
        ofi = 0.55 * top_imbalance + 0.45 * deep_imbalance
        return Snapshot(
            best_bid,
            best_ask,
            bid_volume,
            ask_volume,
            mid,
            float(best_ask - best_bid),
            bid_levels=bid_levels,
            ask_levels=ask_levels,
            wall_mid=wall_mid,
            fair_mid=wall_mid,
            ofi=ofi,
        )

    def fair_value(self, product: str, snapshots: Dict[str, Snapshot]) -> Optional[Tuple[float, float]]:
        """Estimate product fair value from the direct residual model."""
        model = FAIR_MODELS.get(product)
        if model is None:
            return None
        residual_sd, intercept, coefficients = model
        fair = intercept
        for other_product, coefficient in coefficients.items():
            other_snapshot = snapshots.get(other_product)
            if other_snapshot is None:
                return None
            fair += coefficient * other_snapshot.fair_mid
        if not math.isfinite(fair):
            return None
        return fair, residual_sd

    def family_factor_fair(self, product: str, snapshots: Dict[str, Snapshot]) -> Optional[Tuple[float, float, float]]:
        """Estimate fair value from the product's family factor model."""
        family = PRODUCT_FAMILY.get(product)
        spec = FAMILY_PCA.get(family or "")
        if spec is None:
            return None
        score = 0.0
        for member in spec["products"]:
            snapshot = snapshots.get(member)
            if snapshot is None:
                return None
            score += spec["weights"][member] * (snapshot.fair_mid - spec["means"][member])
        beta, residual_sd = spec["models"][product]
        fair = spec["means"][product] + beta * score
        snapshot = snapshots.get(product)
        if snapshot is None:
            return None
        z_score = (snapshot.fair_mid - fair) / max(1.0, residual_sd)
        return fair, residual_sd, z_score

    def combined_fair_value(self, product: str, snapshots: Dict[str, Snapshot]) -> Optional[Tuple[float, float, float]]:
        """Choose the fair-value model used for live decisions.

        Thin late sleeves use the family factor directly. Broader sleeves use
        the residual model and blend in a small amount of family-factor signal.
        """
        if product in LATE_ACCEL_TARGETS:
            factor = self.family_factor_fair(product, snapshots)
            if factor is None:
                return None
            factor_fair, factor_sd, factor_z = factor
            return factor_fair, self.clamp(factor_sd * 0.62, 60.0, 240.0), factor_z
        base = self.fair_value(product, snapshots)
        if base is None:
            return None
        base_fair, base_sd = base
        factor = self.family_factor_fair(product, snapshots)
        if factor is None:
            return base_fair, base_sd, 0.0
        factor_fair, _, factor_z = factor
        blend = FACTOR_BLEND_BY_PRODUCT.get(product, DEFAULT_FACTOR_BLEND)
        fair = (1.0 - blend) * base_fair + blend * factor_fair
        return fair, base_sd, factor_z

    def base_entry_threshold(self, snapshot: Snapshot, residual_sd: float) -> float:
        """Minimum edge required before opening or adding inventory."""
        return max(MIN_EDGE, MODEL_EDGE_MULT * residual_sd, 0.65 * snapshot.spread + 2.0)

    def filter_values(self, raw: Any, observation_z: float) -> List[float]:
        """Load one filter vector or seed a fresh one from the observation."""
        if isinstance(raw, list) and len(raw) >= REGIME_STATE_FIELDS:
            values = [float(value) for value in raw[:REGIME_STATE_FIELDS]]
            if all(math.isfinite(value) for value in values):
                total = sum(max(0.0, value) for value in values[5:8])
                if total > 1e-9:
                    values[5] = max(0.0, values[5]) / total
                    values[6] = max(0.0, values[6]) / total
                    values[7] = max(0.0, values[7]) / total
                    return values
        return [observation_z, 0.0, 1.0, 0.0, 0.55, 0.68, 0.22, 0.10]

    def hmm_update(
        self,
        prior_values: List[float],
        observation_z: float,
        velocity_z: float,
        innovation_z: float,
        spread_stress: float,
        ofi: float,
    ) -> Tuple[float, float, float]:
        """Update the mean-revert/trend/shock mixture.

        This is not a full hidden Markov model; it is a compact likelihood
        blend tuned for traderData size and speed. The output probabilities
        guide threshold widening and order-size cuts.
        """
        mean_revert, trend, shock = prior_values[5], prior_values[6], prior_values[7]
        # Predict regime probabilities with a little bleed between states.
        pred_mean_revert = 0.91 * mean_revert + 0.07 * trend + 0.12 * shock
        pred_trend = 0.06 * mean_revert + 0.86 * trend + 0.08 * shock
        pred_shock = 0.03 * mean_revert + 0.07 * trend + 0.80 * shock

        # Likelihoods are based on how large the residual move is, whether it
        # aligns with recent velocity, and how stressed the visible book looks.
        abs_innovation = abs(innovation_z)
        abs_velocity = abs(velocity_z)
        alignment = observation_z * velocity_z
        reversion_alignment = self.clamp(-alignment, 0.0, 3.0)
        trend_alignment = self.clamp(alignment, 0.0, 3.0)
        spread_term = self.clamp(spread_stress, 0.0, 4.0)
        ofi_term = self.clamp(abs(ofi), 0.0, 1.0)

        mean_revert_like = math.exp(-0.5 * (abs_innovation / 2.25) ** 2 - 0.5 * (abs_velocity / 1.80) ** 2)
        mean_revert_like *= 1.0 + 0.22 * reversion_alignment
        trend_like = math.exp(-0.5 * (max(0.0, abs_innovation - 3.50) / 2.50) ** 2)
        trend_like *= 0.45 + 0.55 * self.clamp(abs_velocity / 2.0, 0.0, 1.4)
        trend_like *= 1.0 + 0.20 * trend_alignment
        shock_like = 0.10
        shock_like += 0.28 * self.clamp(abs_innovation - 1.10, 0.0, 5.0)
        shock_like += 0.16 * self.clamp(abs_velocity - 1.35, 0.0, 5.0)
        shock_like += 0.35 * spread_term + 0.10 * ofi_term
        shock_like = self.clamp(shock_like, 0.05, 4.0)

        # Normalize back into probabilities. The fallback is the same prior mix
        # used for a fresh filter.
        weighted_mean_revert = pred_mean_revert * max(0.03, mean_revert_like)
        weighted_trend = pred_trend * max(0.03, trend_like)
        weighted_shock = pred_shock * shock_like
        normalizer = weighted_mean_revert + weighted_trend + weighted_shock
        if normalizer <= 1e-9:
            return 0.68, 0.22, 0.10
        return (
            weighted_mean_revert / normalizer,
            weighted_trend / normalizer,
            weighted_shock / normalizer,
        )

    def update_regime_filter(
        self,
        trader_state: Dict[str, Any],
        bucket: str,
        key: str,
        observation_z: float,
        spread_stress: float,
        ofi: float = 0.0,
    ) -> RegimeSignal:
        """Run a tiny Kalman-style filter for one product or family.

        The filter is deliberately modest: estimate where the residual is, how
        fast it is moving, and whether the move looks like mean reversion,
        trend, or shock. That is enough to widen thresholds or cut size without
        turning the uploaded trader into a full research simulator.
        """
        filters = trader_state.setdefault(bucket, {})
        if not isinstance(filters, dict):
            filters = {}
            trader_state[bucket] = filters
        observation = self.clamp(float(observation_z), -REGIME_FILTER_CLIP, REGIME_FILTER_CLIP)
        values = self.filter_values(filters.get(key), observation)
        latent_z, velocity, p00, p01, p11 = values[:5]

        # Predict latent residual and velocity one step forward.
        predicted_latent = latent_z + velocity
        predicted_velocity = REGIME_VELOCITY_DECAY * velocity
        predicted_p00 = p00 + 2.0 * p01 + p11 + REGIME_POSITION_Q
        predicted_p01 = REGIME_VELOCITY_DECAY * (p01 + p11)
        predicted_p11 = REGIME_VELOCITY_DECAY * REGIME_VELOCITY_DECAY * p11 + REGIME_VELOCITY_Q
        measurement_var = 1.0 + 0.25 * self.clamp(spread_stress, 0.0, 4.0) + 0.15 * self.clamp(abs(ofi), 0.0, 1.0)
        measurement_var = self.clamp(measurement_var, REGIME_MEASUREMENT_VAR_MIN, REGIME_MEASUREMENT_VAR_MAX)

        # Correct the prediction with the latest observed residual.
        innovation = self.clamp(observation - predicted_latent, -REGIME_INNOVATION_CLIP, REGIME_INNOVATION_CLIP)
        innovation_var = max(1e-6, predicted_p00 + measurement_var)
        gain_0 = predicted_p00 / innovation_var
        gain_1 = predicted_p01 / innovation_var

        filtered_latent = predicted_latent + gain_0 * innovation
        filtered_velocity = predicted_velocity + gain_1 * innovation
        filtered_p00 = max(REGIME_MIN_VARIANCE, (1.0 - gain_0) * predicted_p00)
        filtered_p01 = (1.0 - gain_0) * predicted_p01
        filtered_p11 = max(REGIME_MIN_VARIANCE, predicted_p11 - gain_1 * predicted_p01)
        innovation_z = innovation / math.sqrt(innovation_var)
        velocity_z = filtered_velocity / math.sqrt(max(REGIME_MIN_VARIANCE, filtered_p11))

        # The HMM probabilities sit alongside the Kalman state in the same
        # compact vector.
        mean_revert, trend, shock = self.hmm_update(
            values,
            filtered_latent,
            velocity_z,
            innovation_z,
            spread_stress,
            ofi,
        )
        filters[key] = [
            filtered_latent,
            filtered_velocity,
            filtered_p00,
            filtered_p01,
            filtered_p11,
            mean_revert,
            trend,
            shock,
        ]
        return RegimeSignal(filtered_latent, velocity_z, innovation_z, mean_revert, trend, shock)

    def family_regime_signals(
        self,
        trader_state: Dict[str, Any],
        snapshots: Dict[str, Snapshot],
    ) -> Dict[str, RegimeSignal]:
        """Build one regime signal per product family."""
        regimes: Dict[str, RegimeSignal] = {}
        for family, spec in FAMILY_PCA.items():
            observations: List[float] = []
            spread_stresses: List[float] = []
            ofis: List[float] = []
            for product in spec["products"]:
                snapshot = snapshots.get(product)
                factor = self.family_factor_fair(product, snapshots)
                if snapshot is None or factor is None:
                    continue
                observations.append(float(factor[2]))
                spread_stresses.append(snapshot.spread / max(MIN_EDGE, MODEL_EDGE_MULT * float(factor[1]), 1.0))
                ofis.append(snapshot.ofi)
            if len(observations) < 3:
                continue
            # Trim the most extreme family residual so one bad print does not
            # dominate the family-level regime.
            sorted_observations = sorted(observations)
            trimmed = sorted_observations[1:-1] if len(sorted_observations) > 3 else sorted_observations
            observation_z = sum(trimmed) / max(1, len(trimmed))
            spread_stress = sum(spread_stresses) / max(1, len(spread_stresses))
            ofi = sum(ofis) / max(1, len(ofis))
            regimes[family] = self.update_regime_filter(trader_state, "f", family, observation_z, spread_stress, ofi)
        return regimes

    def combined_regime_signal(
        self,
        product_regime: Optional[RegimeSignal],
        family_regime: Optional[RegimeSignal],
    ) -> Optional[RegimeSignal]:
        """Blend product and family regimes, favoring the product signal."""
        if product_regime is None:
            return family_regime
        if family_regime is None:
            return product_regime
        return RegimeSignal(
            latent_z=0.70 * product_regime.latent_z + 0.30 * family_regime.latent_z,
            velocity_z=0.70 * product_regime.velocity_z + 0.30 * family_regime.velocity_z,
            innovation_z=product_regime.innovation_z,
            mean_revert=0.70 * product_regime.mean_revert + 0.30 * family_regime.mean_revert,
            trend=0.70 * product_regime.trend + 0.30 * family_regime.trend,
            shock=max(product_regime.shock, 0.80 * family_regime.shock),
        )

    def regime_entry_multiplier(self, side: str, regime: Optional[RegimeSignal]) -> float:
        """Widen or tighten entry thresholds based on regime risk."""
        if regime is None:
            return 1.0
        adverse_velocity = (side == "buy" and regime.velocity_z < -0.35) or (
            side == "sell" and regime.velocity_z > 0.35
        )
        supportive_velocity = (side == "buy" and regime.velocity_z > 0.35) or (
            side == "sell" and regime.velocity_z < -0.35
        )
        multiplier = 1.0 + 0.34 * regime.shock
        if adverse_velocity:
            multiplier += 0.22 * regime.trend + 0.04 * min(3.0, abs(regime.velocity_z))
        elif supportive_velocity:
            multiplier -= 0.08 * regime.mean_revert
        if regime.shock > 0.55:
            multiplier += 0.08
        return self.clamp(multiplier, 0.92, 1.62)

    def regime_order_size_cap(self, side: str, regime: Optional[RegimeSignal], max_qty: int) -> int:
        """Cut order size to one lot during shocky or adverse trends."""
        if regime is None or max_qty <= 1:
            return max_qty
        adverse_velocity = (side == "buy" and regime.velocity_z < -0.55) or (
            side == "sell" and regime.velocity_z > 0.55
        )
        if regime.shock > 0.50 or (regime.trend > 0.50 and adverse_velocity):
            return min(max_qty, 1)
        return max_qty

    def regime_exit_band(self, threshold: float, position: int, regime: Optional[RegimeSignal]) -> float:
        """Decide how close to fair value we are willing to exit inventory."""
        exit_band = EXIT_EDGE_FRACTION * threshold
        if regime is None or position == 0:
            return exit_band
        adverse_inventory = (position > 0 and regime.velocity_z < -0.45) or (
            position < 0 and regime.velocity_z > 0.45
        )
        if adverse_inventory or regime.shock > 0.45:
            exit_band = max(exit_band, (0.44 + 0.22 * regime.shock) * threshold)
        return exit_band

    def add_order(self, orders: List[Order], product: str, price: Optional[int], quantity: int) -> None:
        """Append a valid order, ignoring empty quantity or missing price."""
        if price is None or quantity == 0:
            return
        orders.append(Order(product, int(price), int(quantity)))

    def factor_allows_entry(self, product: str, side: str, factor_z: float, edge: float, threshold: float) -> bool:
        """Block weak entries that fight a strong family-factor residual."""
        limit = SPECIAL_FACTOR_Z_LIMIT if product in SPECIAL_OFI_PRODUCTS else GENERAL_FACTOR_Z_LIMIT
        if side == "buy" and factor_z > limit and edge < threshold * 1.60:
            return False
        if side == "sell" and factor_z < -limit and edge < threshold * 1.60:
            return False
        return True

    def ofi_allows_entry(self, product: str, side: str, snapshot: Snapshot, edge: float, threshold: float) -> bool:
        """Block weak entries that fight visible order-book pressure."""
        if product in LATE_ACCEL_TARGETS:
            if side == "buy" and snapshot.ofi < -0.20 and edge < threshold * 1.80:
                return False
            if side == "sell" and snapshot.ofi > 0.20 and edge < threshold * 1.80:
                return False
        limit = SPECIAL_OFI_OPPOSING_LIMIT if product in SPECIAL_OFI_PRODUCTS else GENERAL_OFI_OPPOSING_LIMIT
        strong_edge_mult = 1.70 if product in SPECIAL_OFI_PRODUCTS else 1.35
        ofi_alpha = -snapshot.ofi
        if side == "buy" and ofi_alpha < -limit and edge < threshold * strong_edge_mult:
            return False
        if side == "sell" and ofi_alpha > limit and edge < threshold * strong_edge_mult:
            return False
        return True

    def trade_flow_score(self, product: str, state: Optional[TradingState]) -> float:
        """Convert recent named market trades into a small directional score."""
        if state is None:
            return 0.0
        trades = state.market_trades.get(product, [])
        if not trades:
            return 0.0
        named_qty = 0
        total_qty = 0
        signed_qty = 0
        for trade in trades:
            quantity = abs(int(trade.quantity))
            total_qty += quantity
            buyer = str(trade.buyer or "")
            seller = str(trade.seller or "")
            if buyer or seller:
                named_qty += quantity
                signed_qty += quantity if buyer and buyer != "SUBMISSION" else 0
                signed_qty -= quantity if seller and seller != "SUBMISSION" else 0
        named_share = named_qty / max(1, total_qty)
        if named_qty < COUNTERPARTY_MIN_NAMED_TRADES or named_share < COUNTERPARTY_MIN_NAMED_SHARE:
            return 0.0
        return max(-1.0, min(1.0, signed_qty / max(1, named_qty)))

    def flow_adjusted_threshold(self, side: str, threshold: float, flow_score: float) -> float:
        """Let confirmed trade flow slightly help or hurt entry thresholds."""
        if flow_score == 0.0:
            return threshold
        support = flow_score if side == "buy" else -flow_score
        return threshold * max(0.90, min(1.15, 1.0 - 0.08 * support))

    def passive_hidden_taker_orders(
        self,
        product: str,
        snapshot: Snapshot,
        side: str,
        position: int,
    ) -> List[Order]:
        """Only enable passive hidden-fill probes after official proof exists."""
        proof = PASSIVE_HIDDEN_TAKER_PROOF.get(product, {})
        if proof.get("official_fill_qty", 0.0) < 4.0 or proof.get("official_pnl", 0.0) <= 0.0:
            return []
        cap = min(self.active_caps().get(product, 0), POSITION_LIMITS[product])
        if cap <= 0:
            return []
        if side == "buy" and position < cap and snapshot.best_bid is not None:
            return [Order(product, int(snapshot.best_bid), min(1, cap - position))]
        if side == "sell" and position > -cap and snapshot.best_ask is not None:
            return [Order(product, int(snapshot.best_ask), -min(1, cap + position))]
        return []

    def dynamic_leader_pressure(self, snapshots: Dict[str, Snapshot], state: TradingState) -> float:
        """Measure whether leader products moved after their latest prints."""
        leaders = (
            "MICROCHIP_CIRCLE",
            "PANEL_1X4",
            "OXYGEN_SHAKE_MORNING_BREATH",
            "SNACKPACK_CHOCOLATE",
        )
        pressure = 0.0
        count = 0
        for product in leaders:
            snapshot = snapshots.get(product)
            trades = state.market_trades.get(product, [])
            if snapshot is None or not trades:
                continue
            qty = sum(abs(int(trade.quantity)) for trade in trades)
            if qty <= 0:
                continue
            trade_price = sum(float(trade.price) * abs(int(trade.quantity)) for trade in trades) / qty
            move = snapshot.fair_mid - trade_price
            if abs(move) < 0.5:
                continue
            pressure += self.clamp(move / max(1.0, snapshot.spread), -3.0, 3.0)
            count += 1
        if count < 2:
            return 0.0
        return pressure / count

    def dynamic_pebbles_lagger_orders(self, snapshots: Dict[str, Snapshot], state: TradingState) -> Dict[str, List[Order]]:
        """Trade the M Pebbles lagger when leader pressure is strong enough.

        This sleeve is deliberately outside the residual-model cap table: the
        official candidate tested it as a one-lot event follower rather than a
        normal fair-value product.
        """
        timestamp = int(state.timestamp)
        pressure = self.dynamic_leader_pressure(snapshots, state)
        orders: Dict[str, List[Order]] = {}
        if abs(pressure) < 0.70 and timestamp < 850000:
            return orders
        for product in ("PEBBLES_M",):
            snapshot = snapshots.get(product)
            if snapshot is None:
                continue
            position = int(state.position.get(product, 0))
            cap = 1
            if timestamp >= 850000:
                if position > 0:
                    self.add_order(orders.setdefault(product, []), product, snapshot.best_bid, -min(1, position, snapshot.bid_volume))
                elif position < 0:
                    self.add_order(orders.setdefault(product, []), product, snapshot.best_ask, min(1, -position, snapshot.ask_volume))
                continue
            if state.market_trades.get(product):
                continue
            if pressure > 0.0 and position < cap:
                self.add_order(orders.setdefault(product, []), product, snapshot.best_ask, min(1, cap - position, snapshot.ask_volume))
            elif pressure < 0.0 and position > -cap:
                self.add_order(orders.setdefault(product, []), product, snapshot.best_bid, -min(1, cap + position, snapshot.bid_volume))
        return {product: product_orders for product, product_orders in orders.items() if product_orders}

    def robot_dishes_orders(self, snapshot: Snapshot, fair: float, position: int, timestamp: int) -> List[Order]:
        """Special short-biased ROBOT_DISHES sleeve."""
        cap = min(self.active_caps().get(ROBOT_DISHES, 0), POSITION_LIMITS[ROBOT_DISHES])
        orders: List[Order] = []
        if cap <= 0:
            return orders
        if timestamp >= ROBOT_DISHES_FLATTEN_AFTER:
            if position > 0:
                self.add_order(orders, ROBOT_DISHES, snapshot.best_bid, -min(1, position, snapshot.bid_volume))
            elif position < 0:
                self.add_order(orders, ROBOT_DISHES, snapshot.best_ask, min(1, -position, snapshot.ask_volume))
            return orders

        threshold = max(ROBOT_DISHES_MIN_EDGE, 0.65 * snapshot.spread + 2.0)
        sell_edge = (snapshot.best_bid or fair) - fair
        if timestamp < ROBOT_DISHES_ENTRY_END and sell_edge > threshold and position > -cap:
            self.add_order(orders, ROBOT_DISHES, snapshot.best_bid, -min(1, cap + position, snapshot.bid_volume))
        if position < 0 and snapshot.best_ask is not None and snapshot.best_ask <= fair + ROBOT_DISHES_EXIT_EDGE:
            self.add_order(orders, ROBOT_DISHES, snapshot.best_ask, min(1, -position, snapshot.ask_volume))
        elif position > 0 and snapshot.best_bid is not None and snapshot.best_bid >= fair - ROBOT_DISHES_EXIT_EDGE:
            self.add_order(orders, ROBOT_DISHES, snapshot.best_bid, -min(1, position, snapshot.bid_volume))
        return orders

    def dp_execution_order(
        self,
        product: str,
        snapshot: Snapshot,
        side: str,
        fair: float,
        threshold: float,
        position: int,
        max_qty: int,
    ) -> Optional[Order]:
        """Choose how far through the visible book to cross.

        The loop scores each extra unit separately, so a large edge can justify
        taking more than the top level while still charging an inventory and
        spread penalty.
        """
        if max_qty <= 0:
            return None
        levels = snapshot.ask_levels if side == "buy" else snapshot.bid_levels
        if not levels:
            return None
        best_qty = 0
        best_price: Optional[int] = None
        best_score = 0.0
        score = 0.0
        qty = 0
        for price, volume in levels:
            for _ in range(max(0, int(volume))):
                if qty >= max_qty:
                    break
                edge = fair - price if side == "buy" else price - fair
                surplus = edge - threshold
                if surplus <= 0.0:
                    continue
                next_position = position + qty + 1 if side == "buy" else position - qty - 1
                inventory_penalty = 0.18 * max(0, abs(next_position) - abs(position))
                score += surplus - inventory_penalty - 0.02 * snapshot.spread
                qty += 1
                if score > best_score:
                    best_score = score
                    best_qty = qty
                    best_price = int(price)
            if qty >= max_qty:
                break
        if best_qty <= 0 or best_price is None:
            return None
        signed_qty = best_qty if side == "buy" else -best_qty
        return Order(product, best_price, signed_qty)

    def model_orders(
        self,
        product: str,
        snapshot: Snapshot,
        fair: float,
        residual_sd: float,
        position: int,
        timestamp: int,
        factor_z: float = 0.0,
        flow_score: float = 0.0,
        regime: Optional[RegimeSignal] = None,
        state: Optional[TradingState] = None,
    ) -> List[Order]:
        """Turn one product's fair-value edge into exchange orders."""
        del state
        if product == ROBOT_DISHES:
            return self.robot_dishes_orders(snapshot, fair, position, timestamp)
        # Thin residual sleeves stay out of the first 100k ticks unless already
        # carrying inventory. This keeps the full-live candidate from taking
        # early official-short risk in those cap-one products.
        if product in LATE_ACCEL_TARGETS and timestamp < 100000 and position == 0:
            return []
        cap = min(self.active_caps().get(product, 0), POSITION_LIMITS[product])
        if cap <= 0:
            return []
        threshold = self.base_entry_threshold(snapshot, residual_sd)
        orders: List[Order] = []
        if timestamp >= self.flatten_after():
            if position > 0:
                self.add_order(orders, product, snapshot.best_bid, -min(ORDER_SIZE, position, snapshot.bid_volume))
            elif position < 0:
                self.add_order(orders, product, snapshot.best_ask, min(ORDER_SIZE, -position, snapshot.ask_volume))
            return orders

        buy_edge = fair - (snapshot.best_ask or fair)
        sell_edge = (snapshot.best_bid or fair) - fair
        buy_threshold = self.flow_adjusted_threshold("buy", threshold, flow_score)
        sell_threshold = self.flow_adjusted_threshold("sell", threshold, flow_score)
        buy_threshold *= self.regime_entry_multiplier("buy", regime)
        sell_threshold *= self.regime_entry_multiplier("sell", regime)

        if product in LATE_ACCEL_TARGETS and position == 0 and regime is not None:
            if factor_z > 0.0 and regime.velocity_z > 0.12:
                return []
            if factor_z < 0.0 and regime.velocity_z < -0.12:
                return []
            if snapshot.spread > max(3.0, residual_sd * 0.22):
                return []

        # Entry side: buy when ask is cheap to fair, sell when bid is rich to
        # fair. Orders are clipped again in `validate_orders` before return.
        if buy_edge > buy_threshold and position < cap:
            max_qty = min(cap - position, POSITION_LIMITS[product] - position)
            if buy_edge > threshold * STRONG_SIGNAL_EDGE_MULT and snapshot.spread <= STRONG_SIGNAL_MAX_SPREAD:
                max_qty = min(max_qty, DP_MAX_ORDER_SIZE)
            else:
                max_qty = min(max_qty, ORDER_SIZE)
            max_qty = self.regime_order_size_cap("buy", regime, max_qty)
            if (
                self.factor_allows_entry(product, "buy", factor_z, buy_edge, threshold)
                and self.ofi_allows_entry(product, "buy", snapshot, buy_edge, threshold)
            ):
                order = self.dp_execution_order(product, snapshot, "buy", fair, buy_threshold, position, max_qty)
                if order is not None:
                    orders.append(order)
                else:
                    orders.extend(self.passive_hidden_taker_orders(product, snapshot, "buy", position))
        elif sell_edge > sell_threshold and position > -cap:
            max_qty = min(cap + position, POSITION_LIMITS[product] + position)
            if sell_edge > threshold * STRONG_SIGNAL_EDGE_MULT and snapshot.spread <= STRONG_SIGNAL_MAX_SPREAD:
                max_qty = min(max_qty, DP_MAX_ORDER_SIZE)
            else:
                max_qty = min(max_qty, ORDER_SIZE)
            max_qty = self.regime_order_size_cap("sell", regime, max_qty)
            if (
                self.factor_allows_entry(product, "sell", factor_z, sell_edge, threshold)
                and self.ofi_allows_entry(product, "sell", snapshot, sell_edge, threshold)
            ):
                order = self.dp_execution_order(product, snapshot, "sell", fair, sell_threshold, position, max_qty)
                if order is not None:
                    orders.append(order)
                else:
                    orders.extend(self.passive_hidden_taker_orders(product, snapshot, "sell", position))

        # Exit side: unwind when the book lets us get close enough to fair. In a
        # shocky regime the acceptable exit band widens so inventory comes down.
        exit_band = self.regime_exit_band(threshold, position, regime)
        if position > 0 and snapshot.best_bid is not None and snapshot.best_bid >= fair - exit_band:
            quantity = min(ORDER_SIZE, position, snapshot.bid_volume)
            self.add_order(orders, product, snapshot.best_bid, -quantity)
        elif position < 0 and snapshot.best_ask is not None and snapshot.best_ask <= fair + exit_band:
            quantity = min(ORDER_SIZE, -position, snapshot.ask_volume)
            self.add_order(orders, product, snapshot.best_ask, quantity)
        return orders

    def validate_orders(self, state: TradingState, raw_result: Dict[str, List[Order]]) -> Dict[str, List[Order]]:
        """Final guardrail: clip aggregate submitted orders to exchange limits.

        Individual sleeves already check caps, but the exchange sees the sum of
        every order returned in the tick. This pass makes the aggregate worst
        case legal even if several sleeves want to trade the same product.
        """
        clean: Dict[str, List[Order]] = {}
        for product, orders in raw_result.items():
            if product not in POSITION_LIMITS:
                continue
            position = int(state.position.get(product, 0))
            buy_room = POSITION_LIMITS[product] - position
            sell_room = POSITION_LIMITS[product] + position
            buy_used = 0
            sell_used = 0
            accepted: List[Order] = []
            for order in orders:
                if not isinstance(order, Order) or order.symbol != product:
                    continue
                quantity = int(order.quantity)
                if quantity > 0:
                    allowed = max(0, buy_room - buy_used)
                    clipped = min(quantity, allowed)
                    if clipped > 0:
                        accepted.append(Order(product, int(order.price), clipped))
                        buy_used += clipped
                elif quantity < 0:
                    allowed = max(0, sell_room - sell_used)
                    clipped = min(-quantity, allowed)
                    if clipped > 0:
                        accepted.append(Order(product, int(order.price), -clipped))
                        sell_used += clipped
            if accepted:
                clean[product] = accepted
        return clean

    def run(self, state: TradingState):
        """Main exchange callback.

        Returns `(orders, conversions, traderData)`. Conversions are unused in
        this round, so the middle value is always zero.
        """
        trader_state = self.load_state(state.traderData)
        if state.timestamp < int(trader_state.get("last", -1)):
            trader_state = self.blank_state()

        # Normalize every visible Round 5 book first. Later model calls can then
        # assume book volumes are positive and missing books are explicit.
        snapshots: Dict[str, Snapshot] = {}
        for product in ROUND5_PRODUCTS:
            depth = state.order_depths.get(product)
            if depth is None:
                continue
            snapshot = self.build_snapshot(depth)
            if snapshot is not None:
                snapshots[product] = snapshot

        # Update regimes before trading so every product sees the latest family
        # and product residual filters.
        family_regimes = self.family_regime_signals(trader_state, snapshots)
        fairs: Dict[str, Tuple[float, float, float]] = {}
        regimes: Dict[str, RegimeSignal] = {}
        for product in FAIR_MODELS:
            snapshot = snapshots.get(product)
            if snapshot is None:
                continue
            fair = self.combined_fair_value(product, snapshots)
            if fair is None:
                continue
            residual_z = (snapshot.fair_mid - fair[0]) / max(1.0, fair[1])
            spread_stress = snapshot.spread / max(1.0, self.base_entry_threshold(snapshot, fair[1]))
            product_regime = self.update_regime_filter(
                trader_state,
                "p",
                product,
                residual_z,
                spread_stress,
                snapshot.ofi,
            )
            family_regime = family_regimes.get(PRODUCT_FAMILY.get(product, ""))
            combined_regime = self.combined_regime_signal(product_regime, family_regime)
            fairs[product] = fair
            if combined_regime is not None:
                regimes[product] = combined_regime

        # Build model-driven orders product by product.
        result: Dict[str, List[Order]] = {}
        for product, fair in fairs.items():
            snapshot = snapshots.get(product)
            if snapshot is None:
                continue
            flow_score = self.trade_flow_score(product, state)
            orders = self.model_orders(
                product,
                snapshot,
                fair[0],
                fair[1],
                int(state.position.get(product, 0)),
                int(state.timestamp),
                factor_z=fair[2],
                flow_score=flow_score,
                regime=regimes.get(product),
                state=state,
            )
            if orders:
                result[product] = orders

        # Pebbles lagger orders are a small separate sleeve driven by leader
        # prints rather than the residual model.
        pebbles_lagger_orders = self.dynamic_pebbles_lagger_orders(snapshots, state)
        for product, product_orders in pebbles_lagger_orders.items():
            if product_orders:
                result.setdefault(product, []).extend(product_orders)

        trader_state["last"] = int(state.timestamp)
        return self.validate_orders(state, result), 0, self.dump_state(trader_state)
