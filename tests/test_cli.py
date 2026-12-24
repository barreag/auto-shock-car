from pathlib import Path

from auto_shock_car.cli import main


def test_cli_fetch_and_train_offline(data_dir, fixture_price_dir, tmp_path: Path):
    panel_path = tmp_path / "panel.csv"
    metrics_path = tmp_path / "metrics.csv"
    assert (
        main(
            [
                "fetch-prices",
                "--offline",
                "--fixture-dir",
                str(fixture_price_dir),
                "--data-dir",
                str(data_dir),
                "--tickers",
                "F",
                "^GSPC",
                "CARZ",
                "XLI",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "build-panel",
                "--offline",
                "--fixture-dir",
                str(fixture_price_dir),
                "--data-dir",
                str(data_dir),
                "--out",
                str(panel_path),
                "--shocks",
                "S03",
                "S05",
                "S10",
                "S07",
            ]
        )
        == 0
    )
    assert panel_path.exists()
    assert (
        main(
            [
                "train-baseline",
                "--panel",
                str(panel_path),
                "--out",
                str(metrics_path),
                "--target",
                "car_0_5",
            ]
        )
        == 0
    )
    assert metrics_path.exists()
