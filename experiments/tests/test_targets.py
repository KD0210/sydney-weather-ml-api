import pandas as pd
import pytest

from weather_ml.targets import climate_comfort_index, weather_hazard_index, whi_to_class


def row(**kw):
    base = dict(temperature_2m=22, relative_humidity_2m=50, wind_speed_10m=10,
                cloud_cover=0, precipitation=0, snowfall=0, wind_gusts_10m=0)
    base.update(kw)
    return pd.DataFrame([base])


def test_cci_perfect_day_is_100():
    assert climate_comfort_index(row()).iloc[0] == pytest.approx(100)


def test_cci_hand_calculated():
    # Temp .75, Hum .6, Wind .5, Cloud .5, Rain .75 -> 64.5
    df = row(temperature_2m=27, relative_humidity_2m=70, wind_speed_10m=30,
             cloud_cover=50, precipitation=5)
    assert climate_comfort_index(df).iloc[0] == pytest.approx(64.5)


def test_cci_all_components_floor_at_zero():
    df = row(temperature_2m=50, relative_humidity_2m=0, wind_speed_10m=80,
             cloud_cover=100, precipitation=40)
    assert climate_comfort_index(df).iloc[0] == pytest.approx(0)


def test_whi_hand_calculated_and_boundary():
    # Rain .5, Wind .5, Cloud 1, Snow 0, Temp 0 -> WHI exactly 50 -> High (2)
    whi = weather_hazard_index(row(precipitation=15, wind_gusts_10m=50, cloud_cover=100))
    assert whi.iloc[0] == pytest.approx(50)
    assert whi_to_class(whi).iloc[0] == 2


def test_whi_caps_at_100():
    df = row(precipitation=100, wind_gusts_10m=200, cloud_cover=100, snowfall=50, temperature_2m=-10)
    assert weather_hazard_index(df).iloc[0] == pytest.approx(100)


@pytest.mark.parametrize("whi,cls", [(0, 0), (24.99, 0), (25, 1), (49.99, 1),
                                     (50, 2), (74.99, 2), (75, 3), (100, 3)])
def test_class_boundaries(whi, cls):
    assert whi_to_class(pd.Series([whi])).iloc[0] == cls
