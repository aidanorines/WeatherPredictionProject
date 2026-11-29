"""Model inputs, built only from data through each row's day t (the forecast day).

    from features import build_features
    from scoring import climatology
    X = build_features(data, climatology(data))  # one row per row of `data`

Both model notebooks and the test notebook use these, so the random forest and gradient boosting see
identical inputs.
"""
import numpy as np
import pandas as pd

from prepare_data import STATIONS

# Added after the progress-report feedback: cold fronts often enter Texas from the northwest.
DIRECTION = ["northwest_anom", "north_gradient", "west_gradient", "northwest_gradient"]
NEIGHBOURS = ["nbr5_anom", "west_anom", "north_anom"] + DIRECTION  # the meso tier
STATEWIDE = ["state_anom", "state_anom_change1"]  # the macro tier


def build_features(data, usual):
    """The 32 features for every row of `data`, as float32. Missing inputs stay NaN."""
    stations = pd.read_csv(STATIONS).set_index("ID")
    clim_today = usual(data.STATION, data.DATE)
    anomaly = data.TMAX - clim_today
    g = data.groupby("STATION", sort=False)
    roll = lambda s, n, k, how="mean": s.groupby(data.STATION, sort=False).transform(
        lambda x: getattr(x.rolling(n, min_periods=k), how)())

    F = pd.DataFrame(index=data.index)
    F["tmax"] = data.TMAX
    for k in range(1, 7):
        F[f"tmax_lag{k}"] = g.TMAX.shift(k)
    F["tmax_change1"] = data.TMAX - F.tmax_lag1
    F["tmax_mean7"] = roll(data.TMAX, 7, 4)
    F["tmax_mean30"] = roll(data.TMAX, 30, 20)
    F["tmin"] = data.TMIN
    F["tmin_lag1"] = g.TMIN.shift(1)
    F["clim_today"] = clim_today
    F["anom"] = anomaly
    F["anom_mean3"] = roll(anomaly, 3, 2)
    F["anom_mean7"] = roll(anomaly, 7, 4)
    F["prcp"] = data.PRCP
    F["prcp_sum7"] = roll(data.PRCP, 7, 4, "sum")
    F["snwd"] = data.SNWD
    F["awnd"] = data.AWND

    # Neighbours: a date x station table of today's anomaly, averaged over each station's neighbours.
    A = anomaly.groupby([data.DATE, data.STATION]).first().unstack()
    loc = stations.loc[A.columns]
    lat, lon = loc.LATITUDE.to_numpy(), loc.LONGITUDE.to_numpy()
    la, lo = np.radians(lat), np.radians(lon)
    hav = (np.sin((la[:, None] - la[None, :]) / 2) ** 2
           + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2)
    dist = 2 * 6371 * np.arcsin(np.sqrt(hav))  # km
    np.fill_diagonal(dist, np.inf)
    nearest = np.zeros_like(dist)
    nearest[np.arange(len(dist))[:, None], np.argsort(dist, axis=1)[:, :5]] = 1
    west = ((lon[None, :] < lon[:, None] - 1) & (dist < 500)).astype(float)  # row: station, column: its neighbours
    north = ((lat[None, :] > lat[:, None] + 1) & (dist < 500)).astype(float)
    northwest = ((lat[None, :] > lat[:, None] + 0.5) & (lon[None, :] < lon[:, None] - 0.5) & (dist < 500)).astype(float)
    values, seen = A.fillna(0).to_numpy(), A.notna().to_numpy().astype(float)
    rows_date, rows_station = A.index.get_indexer(data.DATE), A.columns.get_indexer(data.STATION)
    with np.errstate(invalid="ignore", divide="ignore"):  # no neighbour reported that day: NaN
        for name, W in zip(["nbr5_anom", "west_anom", "north_anom", "northwest_anom"], [nearest, west, north, northwest]):
            F[name] = ((values @ W.T) / (seen @ W.T))[rows_date, rows_station]
    for side in ["north", "west", "northwest"]:  # the difference a front pushes across: that side minus the station
        F[f"{side}_gradient"] = F[f"{side}_anom"] - F.anom
    state = A.mean(axis=1)
    F["state_anom"] = state.to_numpy()[rows_date]
    F["state_anom_change1"] = state.diff().to_numpy()[rows_date]

    F["latitude"] = data.STATION.map(stations.LATITUDE).to_numpy()
    F["longitude"] = data.STATION.map(stations.LONGITUDE).to_numpy()
    F["elevation"] = data.STATION.map(stations.ELEVATION).to_numpy()
    return F.astype("float32")
