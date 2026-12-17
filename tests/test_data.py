from portfolio_template.data import FEATURES, TARGET, make_demo_data


def test_demo_data_has_the_expected_columns():
    df = make_demo_data(n_rows=100)
    assert list(df.columns) == FEATURES + [TARGET]
    assert len(df) == 100


def test_demo_data_has_no_missing_values():
    assert make_demo_data(n_rows=100).isna().sum().sum() == 0
