from app.forecast import cup_strength_warning, is_cup_strength_sample_insufficient


def test_cup_warning_when_a_team_has_little_history_in_that_cup() -> None:
    assert is_cup_strength_sample_insufficient(45, 0, 4)


def test_cup_warning_clears_when_both_teams_have_recent_cup_history() -> None:
    assert not is_cup_strength_sample_insufficient(45, 3, 5)


def test_league_fixtures_do_not_use_cup_warning() -> None:
    assert not is_cup_strength_sample_insufficient(39, 0, 0)


def test_cup_warning_explains_neutral_default_and_missing_league_level_effect() -> None:
    warning = cup_strength_warning(45, 0, 4)

    assert warning is not None
    assert "lig ortalamasında kabul edilir" in warning
    assert "lig seviyeleri" in warning
