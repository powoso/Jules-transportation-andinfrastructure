import pandas as pd
import numpy as np
import pytest
from transport_market.analysis.fta_analysis import FTAAnalyzer

@pytest.fixture
def sample_fta_data():
    data = {
        'project_id': [1, 2, 3, 4],
        'project_type': ['Rail', 'Rail', 'Road', 'Road'],
        'estimated_cost': [100, 200, 50, 60],
        'actual_cost': [150, 220, 50, 66],
        'estimated_duration': [365, 730, 100, 120],
        'actual_duration': [500, 800, 100, 140]
    }
    return pd.DataFrame(data)

def test_calculate_overruns(sample_fta_data):
    analyzer = FTAAnalyzer()
    df_result = analyzer.calculate_overruns(sample_fta_data)

    assert 'cost_overrun_ratio' in df_result.columns
    assert 'schedule_overrun_ratio' in df_result.columns

    # Check specific values
    # Project 1: Cost 150/100 = 1.5, Duration 500/365 = 1.369...
    assert df_result.loc[0, 'cost_overrun_ratio'] == 1.5
    assert df_result.loc[0, 'schedule_overrun_ratio'] == pytest.approx(500/365)

    # Project 3: Cost 50/50 = 1.0, Duration 100/100 = 1.0
    assert df_result.loc[2, 'cost_overrun_ratio'] == 1.0
    assert df_result.loc[2, 'schedule_overrun_ratio'] == 1.0

def test_analyze_by_type(sample_fta_data):
    analyzer = FTAAnalyzer()
    stats = analyzer.analyze_by_type(sample_fta_data)

    assert 'Rail' in stats.index
    assert 'Road' in stats.index

    # Rail Mean Cost Overrun: (1.5 + 1.1) / 2 = 1.3
    expected_rail_cost = (1.5 + 1.1) / 2
    assert stats.loc['Rail', ('cost_overrun_ratio', 'mean')] == pytest.approx(expected_rail_cost)

    # Rail Mean Schedule Overrun: (500/365 + 800/730) / 2
    expected_rail_schedule = (500/365 + 800/730) / 2
    assert stats.loc['Rail', ('schedule_overrun_ratio', 'mean')] == pytest.approx(expected_rail_schedule)

def test_missing_columns():
    analyzer = FTAAnalyzer()
    df = pd.DataFrame({'a': [1, 2]})
    with pytest.raises(ValueError):
        analyzer.analyze_by_type(df)
