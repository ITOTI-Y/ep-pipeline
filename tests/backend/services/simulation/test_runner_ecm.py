from pathlib import Path
from pickle import dump
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pandas as pd
import pytest

from backend.models import ECMParameters, SimulationResult
from backend.models.config_models import IDFFile, WeatherFile
from backend.models.simulation_job import SimulationType
from backend.services.simulation import runner
from backend.utils.config import ConfigManager

IDF_FILE = IDFFile(
    city="Shanghai", building_type="CoA", year=2015, file_path=Path("coa.idf")
)
WEATHER = WeatherFile(
    file_path=Path("tmy.epw"),
    city="Shanghai",
    province="SH",
    wmo_id=583211,
    code="TMY",
)
PARAMS = ECMParameters(building_type="coa", cooling_cop=4.0)


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ConfigManager:
    config = cast(
        ConfigManager,
        SimpleNamespace(
            paths=SimpleNamespace(sim_dir=tmp_path / "sim", log_dir=tmp_path / "logs"),
            optimization=SimpleNamespace(seed=0),
        ),
    )
    monkeypatch.setattr(runner, "_worker_config", lambda _: config)
    return config


def _fake_service(monkeypatch: pytest.MonkeyPatch, *, success: bool) -> list[Path]:
    run_dirs: list[Path] = []

    def build_service(_config, _idf, _weather, _type, output_directory, ecm_params):
        def run() -> SimulationResult:
            run_dirs.append(output_directory)
            result = SimulationResult(
                job_id=uuid4(), building_type="coa", ecm_parameters=ecm_params
            )
            result.success = success
            (output_directory / "eplusout.err").write_text("details")
            (output_directory / "eplusout.sql").write_text("database")
            if success:
                with open(output_directory / "result.pkl", "wb") as f:
                    dump(result, f)
            return result

        return SimpleNamespace(run=run)

    monkeypatch.setattr(runner, "build_service", build_service)
    return run_dirs


def _run(config: ConfigManager, params: ECMParameters = PARAMS) -> Path:
    runner._run_ecm_job("unused", IDF_FILE, WEATHER, 0, params)
    return runner.job_output_dir(config, IDF_FILE, WEATHER, 0, SimulationType.ECM)


def test_successful_case_only_publishes_result(config, monkeypatch) -> None:
    run_dirs = _fake_service(monkeypatch, success=True)

    output_dir = _run(config)

    assert [p.name for p in output_dir.iterdir()] == ["result.pkl"]
    assert not run_dirs[0].is_relative_to(config.paths.sim_dir)
    assert not run_dirs[0].exists()


def test_failed_case_publishes_error_files(config, monkeypatch) -> None:
    run_dirs = _fake_service(monkeypatch, success=False)

    output_dir = _run(config)

    assert [p.name for p in output_dir.iterdir()] == ["eplusout.err"]
    assert not run_dirs[0].exists()


def test_existing_result_is_reused_only_for_same_parameters(
    config, monkeypatch
) -> None:
    run_dirs = _fake_service(monkeypatch, success=True)

    _run(config)
    _run(config)
    assert len(run_dirs) == 1

    _run(config, ECMParameters(building_type="coa", cooling_cop=5.0))
    assert len(run_dirs) == 2


def test_incomplete_type_keeps_outputs_and_is_not_trained(config, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        runner,
        "ParameterSampler",
        lambda *_: SimpleNamespace(sample=lambda **_: [PARAMS, PARAMS]),
    )
    monkeypatch.setattr(runner, "Parallel", lambda **_: list)
    monkeypatch.setattr(runner, "delayed", lambda _: lambda *_: None)
    monkeypatch.setattr(
        runner, "collect_ecm_rows", lambda *_: pd.DataFrame({"code": ["TMY"]})
    )
    monkeypatch.setattr(
        runner, "train_and_save_surrogate_model", lambda *_: calls.append("train")
    )
    monkeypatch.setattr(runner, "delete_ecm_outputs", lambda *_: calls.append("delete"))

    with pytest.raises(RuntimeError, match="shanghai/coa"):
        runner.parallel_run(
            SimulationType.ECM,
            [(IDF_FILE, WEATHER, 0, None)],
            1,
            lambda _: None,
            config,
            "unused",
        )

    assert calls == []
