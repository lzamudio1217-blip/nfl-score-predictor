"""Stadium locations, for travel distance and time-zone shift."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET, CT = "America/New_York", "America/Chicago"
MT, PT = "America/Denver", "America/Los_Angeles"

# stadium_id: (latitude, longitude, time zone)
STADIUMS = {
    "ATL00": (33.758, -84.401, ET), "ATL97": (33.755, -84.401, ET),
    "BAL00": (39.278, -76.623, ET), "BOS00": (42.091, -71.264, ET),
    "BOS99": (42.093, -71.267, ET), "BRG00": (30.412, -91.184, CT),
    "BUF00": (42.774, -78.787, ET), "BUF01": (43.641, -79.389, "America/Toronto"),
    "CAR00": (35.226, -80.853, ET), "CHI98": (41.862, -87.617, CT),
    "CHI99": (40.099, -88.236, CT), "CIN00": (39.095, -84.516, ET),
    "CIN99": (39.097, -84.507, ET), "CLE00": (41.506, -81.700, ET),
    "DAL00": (32.748, -97.093, CT), "DAL99": (32.840, -96.911, CT),
    "DEN00": (39.744, -105.020, MT), "DEN99": (39.746, -105.022, MT),
    "DET00": (42.340, -83.046, ET), "DET99": (42.646, -83.255, ET),
    "FRA00": (50.069, 8.646, "Europe/Berlin"),
    "GER00": (48.219, 11.625, "Europe/Berlin"),
    "MUN01": (48.219, 11.625, "Europe/Berlin"),
    "GNB00": (44.501, -88.062, CT), "HOU00": (29.685, -95.411, CT),
    "IND00": (39.760, -86.164, "America/Indiana/Indianapolis"),
    "IND99": (39.764, -86.163, "America/Indiana/Indianapolis"),
    "JAX00": (30.324, -81.637, ET), "KAN00": (39.049, -94.484, CT),
    "LAX01": (33.953, -118.339, PT), "LAX97": (33.864, -118.261, PT),
    "LAX99": (34.014, -118.288, PT),
    "LON00": (51.556, -0.280, "Europe/London"),
    "LON01": (51.456, -0.342, "Europe/London"),
    "LON02": (51.604, -0.066, "Europe/London"),
    "MAD01": (40.453, -3.688, "Europe/Madrid"),
    "BER00": (52.515, 13.239, "Europe/Berlin"),
    "DUB00": (53.361, -6.251, "Europe/Dublin"),
    "MEL00": (-37.820, 144.983, "Australia/Melbourne"),
    "MEX00": (19.303, -99.150, "America/Mexico_City"),
    "MIA00": (25.958, -80.239, ET), "MIN00": (44.974, -93.258, CT),
    "MIN01": (44.974, -93.258, CT), "MIN98": (44.977, -93.225, CT),
    "NAS00": (36.166, -86.771, CT), "NOR00": (29.951, -90.081, CT),
    "NYC00": (40.812, -74.077, ET), "NYC01": (40.814, -74.074, ET),
    "OAK00": (37.752, -122.201, PT), "PAR00": (48.924, 2.360, "Europe/Paris"),
    "PHI00": (39.901, -75.168, ET), "PHI99": (39.907, -75.171, ET),
    "PHO00": (33.528, -112.263, "America/Phoenix"),
    "PHO99": (33.426, -111.933, "America/Phoenix"),
    "PIT00": (40.447, -80.016, ET), "PIT99": (40.447, -80.013, ET),
    "RIO00": (-22.912, -43.230, "America/Sao_Paulo"),
    "SAN00": (29.417, -98.479, CT),
    "SAO00": (-23.545, -46.474, "America/Sao_Paulo"),
    "SDG00": (32.783, -117.120, PT), "SEA00": (47.595, -122.332, PT),
    "SEA98": (47.595, -122.331, PT), "SEA99": (47.650, -122.302, PT),
    "SFO00": (37.714, -122.386, PT), "SFO01": (37.403, -121.970, PT),
    "STL00": (38.633, -90.189, CT), "TAM00": (27.976, -82.503, ET),
    "VEG00": (36.091, -115.184, PT), "WAS00": (38.908, -76.864, ET),
}

# The source lists these neutral-site games at the home team's stadium.
VENUE_FIXES = {
    "2025_01_KC_LAC": "SAO00", "2025_04_MIN_PIT": "DUB00",
    "2025_05_MIN_CLE": "LON02", "2025_06_DEN_NYJ": "LON02",
    "2025_07_LA_JAX": "LON00", "2025_10_ATL_IND": "BER00",
    "2025_11_WAS_MIA": "MAD01", "2026_05_PHI_JAX": "LON02",
}


def miles(a: str, b: str) -> float:
    """Great-circle distance between two stadiums."""
    lat1, lon1 = np.radians(STADIUMS[a][:2])
    lat2, lon2 = np.radians(STADIUMS[b][:2])
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return float(3958.8 * 2 * np.arcsin(np.sqrt(h)))


def hours_shift(home_base: str, venue: str, day: pd.Timestamp) -> float:
    """Clock change on arrival. Positive means the team travelled east."""
    noon = day + pd.Timedelta(hours=12)
    offsets = [
        noon.tz_localize(ZoneInfo(STADIUMS[s][2])).utcoffset().total_seconds()
        for s in (home_base, venue)
    ]
    shift = (offsets[1] - offsets[0]) / 3600
    return (shift + 12) % 24 - 12  # shortest way round the clock
