from collections import Counter
from pathlib import Path

import pytest

from bench.corpus import DATA, LANGUAGES, UNITS_RU, generate_data, load_corpus
from bench.retrieval import DocumentIndex


def test_generated_fixtures_are_stable(tmp_path: Path) -> None:
    generate_data(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        path.name for path in DATA.iterdir()
    )
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (DATA / path.name).read_bytes()


def test_languages_share_facts_and_splits() -> None:
    en_fragments, en_questions = load_corpus("en")
    ru_fragments, ru_questions = load_corpus("ru")
    assert [fragment.fragment_id for fragment in en_fragments] == [
        fragment.fragment_id for fragment in ru_fragments
    ]
    for en, ru in zip(en_questions, ru_questions, strict=True):
        assert (en.question_id, en.split, en.gold_fragments) == (
            ru.question_id,
            ru.split,
            ru.gold_fragments,
        )
        for value_en, value_ru in zip(en.gold_values, ru.gold_values, strict=True):
            number, unit = value_en.split(maxsplit=1)
            assert value_ru == f"{number.replace('.', ',')} {UNITS_RU[unit]}"


@pytest.mark.parametrize("lang", LANGUAGES)
def test_retrieval_covers_every_question(lang: str) -> None:
    fragments, questions = load_corpus(lang)
    assert (
        sorted(Counter(fragment.title for fragment in fragments).values()) == [6] * 12
    )
    assert Counter(question.split for question in questions) == {"dev": 15, "test": 25}
    index = DocumentIndex(fragments)
    for question in questions:
        hits = index.search(question.question)
        assert len(hits) <= 5
        assert set(question.gold_fragments) <= {hit["fragment_id"] for hit in hits}, (
            question.question_id,
            hits,
        )
        for value, reference in zip(
            question.gold_values, question.gold_fragments, strict=True
        ):
            opened = index.open(reference)
            assert value in opened["fragment"]["text"]
            assert len(opened["page"]) == 2
            assert opened["fragment"] in opened["page"]
            assert {part["page"] for part in opened["page"]} == {
                opened["fragment"]["page"]
            }
            assert {part["title"] for part in opened["page"]} == {
                opened["fragment"]["title"]
            }
    assert index.search("zzzzjjjjkkkk") == []
