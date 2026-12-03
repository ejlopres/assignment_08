"""
classify.py — why did each visit happen?

Every visit gets one of the five reasons in settings.REASONS:

    on the way to work   stopped on the trip from home to work
    during work          a break from work, near work
    on the way home      stopped on the trip from work to home
    near home            near where they live (weekends, mornings off, evenings)
    other                none of these: an event, shopping, visiting a friend

The rules combine WHEN (hour, weekday) with WHERE (detour, d_work, d_home,
has_work). A commute reason needs a saved Work, the right part of a weekday, and a
shop that sits on (or close to) the route. Anything not near home, near work or on
the route is "other".

Cut-offs are named constants so they are easy to find and tune.
"""

import numpy as np
import pandas as pd

from .settings import (
    DURING_WORK,
    NEAR_HOME,
    ON_THE_WAY_HOME,
    ON_THE_WAY_TO_WORK,
    OTHER,
)

WORK_STARTS_BY = 10.0     # hour: weekday visits before this are the commute in
WORK_ENDS_BY = 15.5       # hour: weekday visits before this are during work
EVENING_ENDS_BY = 19.5    # hour: weekday visits before this are the commute home

ON_ROUTE_KM = 1.0         # a shop adding at most this much detour is "on the way"
NEAR_WORK_KM = 1.5        # within this of Work: a break from work
NEAR_HOME_KM = 2.5        # within this of Home: a near-home visit


def classify_visits(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` (from add_features) with a new `reason` column: one of the five
    reasons in settings.REASONS for every row.

    A new DataFrame, same rows in the same order; `visits` is not changed.

    `np.select` checks the conditions in order and gives each row the reason of
    the first one that is true. Missing d_work / detour (no saved Work) make every
    work-related comparison False, so those members can only be near home or other.
    """
    result = visits.copy()
    weekday = result["weekday"].astype(bool)
    hour = result["hour"]
    on_route = result["detour"] <= ON_ROUTE_KM
    near_work = result["d_work"] <= NEAR_WORK_KM
    near_home = result["d_home"] <= NEAR_HOME_KM

    morning = weekday & (hour < WORK_STARTS_BY)
    midday = weekday & (hour >= WORK_STARTS_BY) & (hour < WORK_ENDS_BY)
    evening = weekday & (hour >= WORK_ENDS_BY) & (hour < EVENING_ENDS_BY)

    result["reason"] = np.select(
        [
            morning & on_route,
            midday & near_work,
            evening & on_route,
            near_home,
        ],
        [ON_THE_WAY_TO_WORK, DURING_WORK, ON_THE_WAY_HOME, NEAR_HOME],
        default=OTHER,
    )
    return result
