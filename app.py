"""Консольний застосунок попередньої оцінки ризику серцево-судинних захворювань (ССЗ).

Завантажує найкращу модель, навчену в ноутбуці notebooks/heart_disease.ipynb
(конвеєр обробки даних + класифікатор + поріг рішення), запитує в користувача
13 клінічних показників і виводить оцінку: «Ризик ССЗ: ВИСОКИЙ» або «Ризик ССЗ: НИЗЬКИЙ».

Запуск:
    uv run python app.py            # інтерактивне введення показників пацієнта
    uv run python app.py --demo     # прогноз для вбудованих контрольних профілів
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class FeatureSpec:
    """Опис однієї клінічної ознаки для введення та валідації."""

    name: str
    prompt: str
    kind: str                      # "float" | "int" | "choice"
    min_value: float | None = None
    max_value: float | None = None
    choices: dict[int, str] | None = None
    optional: bool = False         # можна пропустити (значення заповнить конвеєр моделі)


FEATURE_SPECS: list[FeatureSpec] = [
    FeatureSpec("age", "Вік, років", "int", 18, 100),
    FeatureSpec("sex", "Стать", "choice", choices={1: "чоловіча", 0: "жіноча"}),
    FeatureSpec("cp", "Тип болю в грудях", "choice",
                choices={1: "типова стенокардія", 2: "атипова стенокардія",
                         3: "неангінальний біль", 4: "безсимптомний (болю немає)"}),
    FeatureSpec("trestbps", "Артеріальний тиск у спокої, мм рт. ст.", "float", 70, 250),
    FeatureSpec("chol", "Загальний холестерин, мг/дл", "float", 100, 650),
    FeatureSpec("fbs", "Цукор крові натщесерце > 120 мг/дл", "choice", choices={1: "так", 0: "ні"}),
    FeatureSpec("restecg", "ЕКГ у спокої", "choice",
                choices={0: "норма", 1: "аномалія сегмента ST-T", 2: "гіпертрофія лівого шлуночка"}),
    FeatureSpec("thalach", "Максимальна ЧСС під час навантаження, уд/хв", "float", 60, 220),
    FeatureSpec("exang", "Стенокардія під час фізичного навантаження", "choice", choices={1: "так", 0: "ні"}),
    FeatureSpec("oldpeak", "Депресія сегмента ST при навантаженні, мм", "float", 0, 10),
    FeatureSpec("slope", "Нахил пікового сегмента ST", "choice",
                choices={1: "висхідний", 2: "плоский", 3: "низхідний"}),
    FeatureSpec("ca", "Кількість великих судин, забарвлених при флюороскопії", "int", 0, 3,
                optional=True),
    FeatureSpec("thal", "Таллієва сцинтиграфія міокарда", "choice",
                choices={3: "норма", 6: "фіксований дефект", 7: "оборотний дефект"}, optional=True),
]

# Контрольні профілі для демонстрації та функціонального тестування
DEMO_PATIENTS: dict[str, dict[str, float]] = {
    "ТК-01: молода жінка без факторів ризику": dict(
        age=36, sex=0, cp=3, trestbps=118, chol=190, fbs=0, restecg=0, thalach=178,
        exang=0, oldpeak=0.0, slope=1, ca=0, thal=3),
    "ТК-02: чоловік середнього віку, помірні показники": dict(
        age=50, sex=1, cp=2, trestbps=135, chol=235, fbs=0, restecg=0, thalach=158,
        exang=0, oldpeak=0.6, slope=1, ca=0, thal=3),
    "ТК-03: чоловік з вираженою ішемією при навантаженні": dict(
        age=64, sex=1, cp=4, trestbps=160, chol=280, fbs=1, restecg=2, thalach=112,
        exang=1, oldpeak=3.0, slope=2, ca=2, thal=7),
    "ТК-04: жінка старшого віку зі стенокардією напруги": dict(
        age=61, sex=0, cp=4, trestbps=150, chol=300, fbs=0, restecg=2, thalach=128,
        exang=1, oldpeak=2.0, slope=2, ca=1, thal=7),
    "ТК-05: «атиповий» пацієнт без флюороскопії та сцинтиграфії": dict(
        age=58, sex=1, cp=4, trestbps=140, chol=260, fbs=0, restecg=0, thalach=140,
        exang=1, oldpeak=1.2, slope=2, ca=math.nan, thal=math.nan),
}


def parse_value(raw: str, spec: FeatureSpec) -> float:
    """Перетворює введений рядок на значення ознаки; при помилці кидає ValueError з поясненням."""
    text = raw.strip().replace(",", ".")
    if text in {"", "?", "-"}:
        if spec.optional:
            return math.nan
        raise ValueError("значення обов'язкове")
    try:
        value = float(text)
    except ValueError:
        raise ValueError("введіть число") from None
    if not math.isfinite(value):
        raise ValueError("введіть скінченне число")

    if spec.kind == "choice":
        assert spec.choices is not None
        if not value.is_integer() or int(value) not in spec.choices:
            allowed = ", ".join(str(k) for k in spec.choices)
            raise ValueError(f"оберіть один із варіантів: {allowed}")
        return float(int(value))

    if spec.kind == "int" and not value.is_integer():
        raise ValueError("введіть ціле число")
    if not (spec.min_value <= value <= spec.max_value):
        raise ValueError(f"значення має бути в межах від {spec.min_value:g} до {spec.max_value:g}")
    return value


def format_prompt(spec: FeatureSpec) -> str:
    """Текст запиту для однієї ознаки."""
    if spec.kind == "choice":
        options = "; ".join(f"{k} — {v}" for k, v in spec.choices.items())
        hint = f"[{options}]"
    else:
        hint = f"[{spec.min_value:g}–{spec.max_value:g}]"
    if spec.optional:
        hint += " (Enter — якщо невідомо)"
    return f"• {spec.prompt} {hint}: "


def ask_patient(input_fn=input, print_fn=print) -> dict[str, float]:
    """Покрокове опитування з повторним запитом при некоректному введенні."""
    patient: dict[str, float] = {}
    for spec in FEATURE_SPECS:
        while True:
            try:
                patient[spec.name] = parse_value(input_fn(format_prompt(spec)), spec)
                break
            except ValueError as err:
                print_fn(f"  [Помилка] {err}. Спробуйте ще раз.")
    return patient


def load_model(path: Path = MODEL_PATH) -> dict:
    """Завантажує збережений артефакт моделі.

    joblib використовує pickle, тому завантажувати можна лише довірений файл —
    тут це модель, створена власним ноутбуком проєкту (models/best_model.joblib).
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Файл моделі '{path}' не знайдено. Спочатку виконайте ноутбук notebooks/heart_disease.ipynb.")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):  # підтримка файлу, де збережено лише конвеєр
        artifact = {"pipeline": artifact}
    artifact.setdefault("threshold", DEFAULT_THRESHOLD)
    artifact.setdefault("features", [s.name for s in FEATURE_SPECS])
    artifact.setdefault("model_name", type(artifact["pipeline"]).__name__)
    return artifact


def predict_risk(artifact: dict, patient: dict[str, float]) -> tuple[float, bool]:
    """Повертає (імовірність ССЗ, чи високий ризик) для одного пацієнта."""
    row = pd.DataFrame([patient])[artifact["features"]]
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    return probability, probability >= float(artifact["threshold"])


def format_result(probability: float, high_risk: bool, threshold: float) -> str:
    verdict = ("Ризик ССЗ: ВИСОКИЙ — рекомендована консультація кардіолога та додаткове обстеження"
               if high_risk else "Ризик ССЗ: НИЗЬКИЙ")
    return (f"Оцінена ймовірність ССЗ: {probability:.1%} (поріг рішення: {threshold:.0%})\n"
            f"ВИСНОВОК: {verdict}")


def print_header(artifact: dict) -> None:
    print("=" * 72)
    print("  СИСТЕМА ПОПЕРЕДНЬОЇ ОЦІНКИ РИЗИКУ СЕРЦЕВО-СУДИННИХ ЗАХВОРЮВАНЬ")
    print("=" * 72)
    print(f"Модель: {artifact['model_name']}; поріг рішення τ = {artifact['threshold']:.2f}")
    print("Увага: результат є допоміжною оцінкою і не замінює консультацію лікаря.")


def run_demo(artifact: dict) -> None:
    threshold = float(artifact["threshold"])
    for title, patient in DEMO_PATIENTS.items():
        probability, high = predict_risk(artifact, patient)
        print("\n" + "-" * 72)
        print(title)
        print("  " + ", ".join(f"{k}={'—' if math.isnan(v) else f'{v:g}'}" for k, v in patient.items()))
        print("  " + format_result(probability, high, threshold).replace("\n", "\n  "))


def run_interactive(artifact: dict) -> None:
    threshold = float(artifact["threshold"])
    while True:
        print("\nВведіть клінічні показники пацієнта (десятковий роздільник — крапка або кома):")
        patient = ask_patient()
        probability, high = predict_risk(artifact, patient)
        print("\n" + "-" * 72)
        print(format_result(probability, high, threshold))
        print("-" * 72)
        if input("\nПеревірити іншого пацієнта? (т/н): ").strip().lower() not in {"т", "так", "y", "yes"}:
            break


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # стійкість до обмежених кодувань консолі Windows
    parser = argparse.ArgumentParser(description="Оцінка ризику ССЗ за клінічними показниками.")
    parser.add_argument("--demo", action="store_true", help="прогноз для вбудованих контрольних профілів")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="шлях до файлу моделі (.joblib)")
    args = parser.parse_args(argv)

    try:
        artifact = load_model(args.model)
    except FileNotFoundError as err:
        print(f"[Помилка] {err}")
        return 1

    print_header(artifact)
    try:
        run_demo(artifact) if args.demo else run_interactive(artifact)
    except (KeyboardInterrupt, EOFError):
        print("\nРоботу завершено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
