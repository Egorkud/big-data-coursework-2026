"""Функціональні тести консольного застосунку app.py."""

import math

import pytest

import app

SPECS = {s.name: s for s in app.FEATURE_SPECS}


@pytest.fixture(scope="module")
def artifact():
    if not app.MODEL_PATH.exists():
        pytest.skip("модель ще не навчена: виконайте notebooks/heart_disease.ipynb")
    return app.load_model()


# ---------------------------------------------------------------- валідація введення
@pytest.mark.parametrize("raw, expected", [("54", 54.0), (" 61 ", 61.0)])
def test_parse_valid_int(raw, expected):
    assert app.parse_value(raw, SPECS["age"]) == expected


def test_parse_decimal_comma():
    assert app.parse_value("1,4", SPECS["oldpeak"]) == pytest.approx(1.4)


@pytest.mark.parametrize("raw", ["abc", "-5", "150", "54.5", "", "nan", "inf"])
def test_parse_invalid_age(raw):
    with pytest.raises(ValueError):
        app.parse_value(raw, SPECS["age"])


@pytest.mark.parametrize("raw", ["0", "5", "2.5", "x"])
def test_parse_invalid_choice(raw):
    with pytest.raises(ValueError):
        app.parse_value(raw, SPECS["cp"])


def test_parse_optional_missing():
    assert math.isnan(app.parse_value("", SPECS["ca"]))
    assert math.isnan(app.parse_value("?", SPECS["thal"]))


def test_ask_patient_retries_after_errors():
    answers = iter(["abc", "-5", "45", "1", "2", "130", "210", "0", "0", "165", "0", "0,4", "1", "", "3"])
    errors = []
    patient = app.ask_patient(input_fn=lambda _: next(answers), print_fn=errors.append)
    assert len(errors) == 2
    assert patient["age"] == 45 and patient["oldpeak"] == pytest.approx(0.4)
    assert math.isnan(patient["ca"])
    assert list(patient) == [s.name for s in app.FEATURE_SPECS]


# ---------------------------------------------------------------- модель і прогноз
def test_artifact_structure(artifact):
    assert 0 < artifact["threshold"] < 1
    assert set(artifact["features"]) == {s.name for s in app.FEATURE_SPECS}


@pytest.mark.parametrize("title, expected_high", [
    ("ТК-01: молода жінка без факторів ризику", False),
    ("ТК-02: чоловік середнього віку, помірні показники", False),
    ("ТК-03: чоловік з вираженою ішемією при навантаженні", True),
    ("ТК-04: жінка старшого віку зі стенокардією напруги", True),
])
def test_demo_profiles(artifact, title, expected_high):
    probability, high = app.predict_risk(artifact, app.DEMO_PATIENTS[title])
    assert 0.0 <= probability <= 1.0
    assert high is expected_high


def test_missing_optional_values_are_imputed(artifact):
    probability, _ = app.predict_risk(artifact, app.DEMO_PATIENTS["ТК-05: «атиповий» пацієнт без флюороскопії та сцинтиграфії"])
    assert 0.0 <= probability <= 1.0


def test_risk_increases_with_ischemia_signs(artifact):
    base = dict(app.DEMO_PATIENTS["ТК-02: чоловік середнього віку, помірні показники"])
    worse = base | {"exang": 1, "oldpeak": 2.5, "ca": 2, "thal": 7}
    assert app.predict_risk(artifact, worse)[0] > app.predict_risk(artifact, base)[0]


def test_missing_model_file(tmp_path, capsys):
    assert app.main(["--model", str(tmp_path / "none.joblib")]) == 1
    assert "не знайдено" in capsys.readouterr().out


def test_demo_runs(capsys):
    if not app.MODEL_PATH.exists():
        pytest.skip("модель ще не навчена")
    assert app.main(["--demo"]) == 0
    out = capsys.readouterr().out
    assert out.count("ВИСНОВОК") == len(app.DEMO_PATIENTS)
