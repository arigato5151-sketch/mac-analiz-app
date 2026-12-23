from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_operations_describes_current_github_cron_times() -> None:
    operations = (ROOT / "OPERATIONS.md").read_text(encoding="utf-8")

    assert "06:17" in operations
    assert "14:00" in operations and "01:30" in operations
    assert "03:17, 07:17, 11:17, 15:17, 19:17 ve 23:17" in operations


def test_readme_describes_only_the_two_current_coupon_variants() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "dengeli ve karma iki kupon" in readme.casefold()
    assert "temkinli, dengeli ve karma üç kupon" not in readme.casefold()


def test_requirements_use_the_patched_pillow_commit() -> None:
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")

    assert "streamlit==1.68.0" in requirements
    assert (
        "pillow @ git+https://github.com/python-pillow/pillow.git@"
        "f1d7ae17507a9131ee5f7599dd045a6ef4d40e08"
    ) in requirements.casefold()

