"""Generate both views of the fictional Folded Kite Annex from one fact set."""

import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .jsonl import encode_row, read_rows

DATA = Path(__file__).resolve().parents[1] / "data"
LANGUAGES = ("en", "ru")
SEED = 4417


@dataclass(frozen=True)
class Fragment:
    fragment_id: str
    title: str
    page: int
    text: str


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    gold_values: list[str]
    gold_fragments: list[str]
    split: str


@dataclass(frozen=True)
class Measure:
    en: str
    ru: str
    unit: str
    numbers: tuple[int | float, ...]


@dataclass(frozen=True)
class Document:
    en: str
    ru: str
    context: tuple[str, str]
    verification: tuple[str, str]
    measures: tuple[Measure, ...]


UNITS_RU = {
    "m³/h": "м³/ч",
    "Pa": "Па",
    "mm": "мм",
    "min": "мин",
    "m": "м",
    "kN/m²": "кН/м²",
    "kN": "кН",
    "L": "л",
    "L/s": "л/с",
    "kPa": "кПа",
    "kWh/m²": "кВт·ч/м²",
    "W/(m²·K)": "Вт/(м²·К)",
    "kW": "кВт",
    "credits": "кредитов",
}

DOCUMENTS = (
    Document(
        "Workshop supply air",
        "Приточная вентиляция мастерской",
        (
            "The supply unit serves the assembly benches on the mezzanine. The branch to the enclosed finishing booth is scheduled separately.",
            "Приточная установка обслуживает сборочные верстаки на антресоли. Ветка к закрытой окрасочной камере рассчитывается отдельно.",
        ),
        (
            "Record the occupied-mode flow at the main balance damper with the access panels and external doors closed.",
            "Замер расхода в рабочем режиме выполняют на главной балансировочной заслонке при закрытых люках и наружных дверях.",
        ),
        (
            Measure(
                "occupied supply airflow",
                "расход притока в рабочем режиме",
                "m³/h",
                (1340, 1420, 1560),
            ),
            Measure(
                "available external static pressure",
                "располагаемый внешний напор",
                "Pa",
                (185, 210, 235),
            ),
            Measure(
                "main supply duct diameter",
                "диаметр магистрального приточного воздуховода",
                "mm",
                (315, 355, 400),
            ),
            Measure(
                "filter rack depth", "глубина кассеты фильтров", "mm", (96, 116, 138)
            ),
        ),
    ),
    Document(
        "Kiln room extract",
        "Вытяжная вентиляция печной",
        (
            "A dedicated extract fan draws from the canopy above the test kiln. The fan discharge rises through the service bay roof.",
            "Вытяжной вентилятор забирает воздух из зонта над испытательной печью. Выброс выведен через кровлю технического пролёта.",
        ),
        (
            "The air balance record identifies the fan speed and the position of the make-up air louvre at each measurement.",
            "В протоколе наладки для каждого замера указывают частоту вращения вентилятора и положение жалюзи компенсирующего притока.",
        ),
        (
            Measure(
                "canopy extract airflow",
                "расход вытяжки через зонт",
                "m³/h",
                (810, 920, 1040),
            ),
            Measure(
                "duct pressure at the canopy",
                "давление в воздуховоде у зонта",
                "Pa",
                (92, 106, 118),
            ),
            Measure(
                "fan overrun after shutdown",
                "задержка выключения вытяжки после остановки печи",
                "min",
                (14, 17, 19),
            ),
            Measure(
                "canopy projection beyond the kiln",
                "вылет зонта за габарит печи",
                "mm",
                (220, 260, 290),
            ),
        ),
    ),
    Document(
        "Archive fire compartment",
        "Противопожарный отсек архива",
        (
            "The archive enclosure continues from the structural slab to the underside of the roof deck. Cable risers cross its north partition.",
            "Ограждение архива доводят от несущей плиты до нижней поверхности настила покрытия. Кабельные стояки проходят через северную перегородку.",
        ),
        (
            "The handover register includes a photograph of each cable penetration before access to the ceiling void is closed.",
            "В исполнительный журнал включают фотографию каждой кабельной проходки до закрытия доступа в запотолочное пространство.",
        ),
        (
            Measure(
                "partition fire resistance",
                "предел огнестойкости перегородки",
                "min",
                (75, 90, 105),
            ),
            Measure(
                "archive door fire resistance",
                "предел огнестойкости двери архива",
                "min",
                (45, 50, 60),
            ),
            Measure(
                "cable penetration seal depth",
                "глубина заделки кабельной проходки",
                "mm",
                (32, 38, 42),
            ),
            Measure(
                "deflection gap at the partition head",
                "деформационный зазор над перегородкой",
                "mm",
                (16, 20, 24),
            ),
        ),
    ),
    Document(
        "South escape route",
        "Южный путь эвакуации",
        (
            "The south passage links the upper gallery with the protected stair. Dimensions are measured between finished surfaces and fixed obstructions.",
            "Южный коридор соединяет верхнюю галерею с защищённой лестницей. Габариты измеряют между чистовыми поверхностями и стационарными выступами.",
        ),
        (
            "The final walk-through checks the passage with display cases installed and door leaves held at their normal opening angle.",
            "Итоговый проход проверяют после монтажа витрин, удерживая дверные полотна под рабочим углом открывания.",
        ),
        (
            Measure(
                "clear passage width",
                "ширина коридора в свету",
                "mm",
                (1370, 1430, 1490),
            ),
            Measure(
                "maximum travel distance to the stair",
                "наибольшая длина пути до лестницы",
                "m",
                (21.5, 23.8, 25.4),
            ),
            Measure(
                "clear door opening width",
                "ширина дверного проёма в свету",
                "mm",
                (910, 940, 970),
            ),
            Measure(
                "minimum headroom under the landing",
                "минимальная высота прохода под площадкой",
                "mm",
                (2120, 2180, 2240),
            ),
        ),
    ),
    Document(
        "Gallery floor loading",
        "Нагрузки на перекрытие галереи",
        (
            "The gallery spans between the stair core and the glulam edge beam. The load schedule applies to the exhibition bays beyond the core.",
            "Перекрытие галереи опирается на ядро лестничной клетки и краевую балку из клеёной древесины. Ведомость нагрузок относится к выставочным секциям за ядром.",
        ),
        (
            "The concentrated load is checked at midspan over the footprint of a single display plinth.",
            "Сосредоточенную нагрузку проверяют в середине пролёта на площади опирания одной выставочной тумбы.",
        ),
        (
            Measure(
                "gallery imposed floor load",
                "временная равномерная нагрузка на перекрытие галереи",
                "kN/m²",
                (3.4, 3.8, 4.2),
            ),
            Measure(
                "display plinth point load",
                "сосредоточенная нагрузка от выставочной тумбы",
                "kN",
                (6.2, 6.8, 7.4),
            ),
            Measure(
                "raised floor dead load allowance",
                "добавочная постоянная нагрузка от фальшпола",
                "kN/m²",
                (0.36, 0.44, 0.52),
            ),
            Measure(
                "gallery beam clear span",
                "пролёт балки галереи в свету",
                "m",
                (5.7, 6.1, 6.5),
            ),
        ),
    ),
    Document(
        "Canopy support frame",
        "Каркас входного навеса",
        (
            "The canopy frame is supported on two stub columns at the entrance. Roof finishes are carried by secondary members spanning between the outriggers.",
            "Каркас навеса у входа опирается на две короткие стойки. Кровельный настил лежит на второстепенных прогонах между выносными балками.",
        ),
        (
            "Uplift is checked at the column connection with the drainage gutter included in the permanent load.",
            "Отрыв проверяют в узле примыкания к стойке с учётом веса водосточного жёлоба в постоянной нагрузке.",
        ),
        (
            Measure(
                "canopy uplift reaction",
                "опорная реакция навеса на отрыв",
                "kN",
                (11.4, 13.2, 14.6),
            ),
            Measure(
                "canopy roof snow load",
                "снеговая нагрузка на покрытие навеса",
                "kN/m²",
                (1.45, 1.65, 1.85),
            ),
            Measure(
                "outrigger projection", "вылет консольной балки", "m", (2.7, 3.1, 3.3)
            ),
            Measure(
                "column base plate thickness",
                "толщина опорной плиты стойки",
                "mm",
                (18, 22, 26),
            ),
        ),
    ),
    Document(
        "Workshop cold water",
        "Холодное водоснабжение мастерской",
        (
            "The cold-water branch supplies the wash sinks and the hose point in the preparation bay. It can be isolated at the corridor riser.",
            "Ветка холодной воды питает мойки и шланговый кран в подготовительной зоне. Отсечной вентиль расположен на стояке в коридоре.",
        ),
        (
            "Measure residual pressure at the farthest sink while the hose point is drawing its scheduled flow.",
            "Остаточное давление измеряют у дальней мойки при расчётном расходе через шланговый кран.",
        ),
        (
            Measure(
                "cold water branch design flow",
                "расчётный расход в ветке холодной воды",
                "L/s",
                (0.67, 0.74, 0.81),
            ),
            Measure(
                "minimum residual pressure at the sink",
                "минимальное остаточное давление у мойки",
                "kPa",
                (118, 126, 134),
            ),
            Measure(
                "internal diameter of the cold water branch",
                "внутренний диаметр ветки холодной воды",
                "mm",
                (26, 29, 32),
            ),
            Measure(
                "wash sink draw-off flow",
                "расход воды через кран мойки",
                "L/s",
                (0.14, 0.17, 0.19),
            ),
        ),
    ),
    Document(
        "Rainwater reuse storage",
        "Ёмкость оборотного дождевого водоснабжения",
        (
            "The roof collection tank feeds the planting beds through a low-pressure pump. A separate overflow drains by gravity to the surface channel.",
            "Бак сбора воды с кровли подаёт её к клумбам насосом низкого давления. Отдельный перелив самотёком отводит воду в открытый лоток.",
        ),
        (
            "During wet commissioning, observe the pump cut-out and verify that the overflow discharges freely.",
            "При наладке с заполненным баком контролируют отключение насоса и проверяют свободный сток через перелив.",
        ),
        (
            Measure(
                "usable rainwater tank volume",
                "полезный объём бака дождевой воды",
                "L",
                (2750, 3180, 3620),
            ),
            Measure(
                "reuse pump design flow",
                "расчётная подача насоса для полива",
                "L/s",
                (0.55, 0.63, 0.72),
            ),
            Measure(
                "overflow pipe internal diameter",
                "внутренний диаметр переливной трубы",
                "mm",
                (74, 82, 88),
            ),
            Measure(
                "pump low-level cut-out depth",
                "глубина воды при отключении насоса",
                "mm",
                (115, 145, 165),
            ),
        ),
    ),
    Document(
        "Envelope energy model",
        "Энергетическая модель ограждений",
        (
            "The thermal model treats the stair lobby as a separate zone. The north wall entry describes the opaque build-up between the columns.",
            "В тепловой модели лестничный холл выделен в отдельную зону. Для северной стены приведены параметры глухого участка между колоннами.",
        ),
        (
            "The annual heating demand is divided by conditioned floor area and includes the workshop and gallery zones.",
            "Годовой расход тепла на отопление отнесён к отапливаемой площади мастерской и галереи.",
        ),
        (
            Measure(
                "annual heating demand per floor area",
                "удельный годовой расход тепла на отопление",
                "kWh/m²",
                (48, 53, 57),
            ),
            Measure(
                "north wall thermal transmittance",
                "коэффициент теплопередачи северной стены",
                "W/(m²·K)",
                (0.19, 0.22, 0.27),
            ),
            Measure(
                "roof thermal transmittance",
                "коэффициент теплопередачи покрытия",
                "W/(m²·K)",
                (0.13, 0.16, 0.18),
            ),
            Measure(
                "north wall insulation thickness",
                "толщина утеплителя северной стены",
                "mm",
                (155, 175, 195),
            ),
        ),
    ),
    Document(
        "Lighting energy budget",
        "Энергопотребление освещения",
        (
            "The lighting model separates the gallery track lighting from back-of-house fittings. Emergency fittings are excluded from the connected load schedule.",
            "В расчёте трековое освещение галереи выделено отдельно от светильников служебных помещений. Аварийное освещение исключено из ведомости установленной мощности.",
        ),
        (
            "The dimmed gallery scene is measured after the track circuits have been addressed and the display aiming is complete.",
            "Мощность приглушённого освещения галереи замеряют после адресации шинопроводов и окончательной настройки направления света.",
        ),
        (
            Measure(
                "annual lighting energy per floor area",
                "удельный годовой расход энергии на освещение",
                "kWh/m²",
                (14.2, 16.4, 18.6),
            ),
            Measure(
                "gallery connected lighting load",
                "установленная мощность освещения галереи",
                "kW",
                (3.25, 3.65, 4.05),
            ),
            Measure(
                "dimmed gallery scene load",
                "мощность приглушённого освещения галереи",
                "kW",
                (1.25, 1.55, 1.95),
            ),
            Measure(
                "back-of-house connected lighting load",
                "установленная мощность освещения служебных помещений",
                "kW",
                (0.85, 1.05, 1.15),
            ),
        ),
    ),
    Document(
        "Interior fit-out estimate",
        "Смета внутренней отделки",
        (
            "The estimate covers installation within the annex shell. Rates are expressed in the project's fictional accounting credits.",
            "Смета охватывает монтаж внутри существующего контура пристройки. Стоимость указана в условных расчётных кредитах проекта.",
        ),
        (
            "The raised floor item includes pedestals, perimeter trims and cutouts for floor boxes.",
            "В стоимость фальшпола входят опоры, примыкания по периметру и вырезы под напольные лючки.",
        ),
        (
            Measure(
                "raised floor cost allowance",
                "сметная стоимость фальшпола",
                "credits",
                (8120, 8640, 9170),
            ),
            Measure(
                "joinery cost allowance",
                "сметная стоимость столярных изделий",
                "credits",
                (6270, 6740, 7160),
            ),
            Measure(
                "acoustic wall panel cost allowance",
                "сметная стоимость стеновых акустических панелей",
                "credits",
                (3290, 3730, 4210),
            ),
            Measure(
                "fit-out testing allowance",
                "сметная стоимость испытаний после отделки",
                "credits",
                (1140, 1270, 1390),
            ),
        ),
    ),
    Document(
        "Building services estimate",
        "Смета инженерных систем",
        (
            "The services estimate covers plant, local distribution and commissioning within the annex. The schedule carries supply and installation together.",
            "Смета учитывает оборудование, разводку сетей и пусконаладку внутри пристройки. Поставка и монтаж сведены в единые позиции.",
        ),
        (
            "The controls package includes the sensor points, local panels and functional testing at handover.",
            "В комплект автоматики включены датчики, местные шкафы управления и функциональные испытания при сдаче.",
        ),
        (
            Measure(
                "air handling installation allowance",
                "сметная стоимость монтажа вентиляционной установки",
                "credits",
                (14860, 15620, 16340),
            ),
            Measure(
                "water distribution installation allowance",
                "сметная стоимость монтажа водопроводной разводки",
                "credits",
                (7020, 7510, 7930),
            ),
            Measure(
                "local controls package allowance",
                "сметная стоимость местной автоматики",
                "credits",
                (4920, 5350, 5790),
            ),
            Measure(
                "services commissioning allowance",
                "сметная стоимость пусконаладки инженерных систем",
                "credits",
                (1840, 2130, 2480),
            ),
        ),
    ),
)


def generate(
    lang: str, numbers: list[list[int | float]], dev: set[int]
) -> tuple[list[Fragment], list[Question]]:
    ru = lang == "ru"
    fragments: list[Fragment] = []
    questions: list[Question] = []
    for index, document in enumerate(DOCUMENTS):
        title = document.ru if ru else document.en
        labels = [measure.ru if ru else measure.en for measure in document.measures]
        units = [
            UNITS_RU[measure.unit] if ru else measure.unit
            for measure in document.measures
        ]
        values = [
            (str(number).replace(".", ",") if ru else str(number)) + " " + unit
            for number, unit in zip(numbers[index], units, strict=True)
        ]
        heading = "| Параметр | Значение |" if ru else "| Parameter | Value |"
        texts = [
            document.context[ru],
            *(
                f"{heading}\n|---|---|\n| {label.capitalize()} | {value} |"
                for label, value in zip(labels[:2], values[:2], strict=True)
            ),
            *(
                f"{label.capitalize()} — {value}."
                for label, value in zip(labels[2:], values[2:], strict=True)
            ),
            document.verification[ru],
        ]
        ids = [f"F{index * 6 + offset + 1}" for offset in range(6)]
        fragments.extend(
            Fragment(fragment_id, title, offset // 2 + 1, body)
            for offset, (fragment_id, body) in enumerate(zip(ids, texts, strict=True))
        )
        selections = [(0,), (1,), (2,)]
        if index % 3 == 0:
            selections.append((0, 3))
        for selection in selections:
            joined = ("» и «" if ru else " and ").join(labels[i] for i in selection)
            if ru:
                question = f"Что указано для «{joined}» в разделе «{title}»?"
            else:
                question = f"In {title.lower()}, what is specified for {joined}?"
            offset = len(questions)
            questions.append(
                Question(
                    f"Q{offset + 1:02}",
                    question,
                    [values[i] for i in selection],
                    [ids[i + 1] for i in selection],
                    "dev" if offset in dev else "test",
                )
            )
    return fragments, questions


def generate_data(destination: Path = DATA) -> None:
    rng = random.Random(SEED)
    numbers = [
        [rng.choice(measure.numbers) for measure in doc.measures] for doc in DOCUMENTS
    ]
    # Give every document one dev question, then sample three more.
    starts = [index * 3 + (index + 2) // 3 for index in range(len(DOCUMENTS))]
    dev = {start + rng.randrange(3) for start in starts}
    dev.update(rng.sample(sorted(set(range(40)) - dev), 3))
    destination.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        fragments, questions = generate(lang, numbers, dev)
        for name, records in (("fragments", fragments), ("questions", questions)):
            path = destination / f"{name}_{lang}.jsonl"
            path.write_text(
                "".join(encode_row(asdict(record)) for record in records),
                encoding="utf-8",
                newline="\n",
            )


def load_corpus(lang: str) -> tuple[list[Fragment], list[Question]]:
    return (
        [Fragment(**row) for row in read_rows(DATA / f"fragments_{lang}.jsonl")],
        [Question(**row) for row in read_rows(DATA / f"questions_{lang}.jsonl")],
    )


if __name__ == "__main__":
    generate_data()
