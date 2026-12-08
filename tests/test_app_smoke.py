"""Headless Streamlit startup check: every tab renders without an exception."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")


def test_dashboard_renders_every_tab_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()

    assert not app.exception, [str(e.value) for e in app.exception]
    # The per-tab guard reports failures as st.error; none should fire.
    assert not [e.value for e in app.error if "could not be rendered" in str(e.value)]
    labels = [tab.label for tab in app.tabs]
    # Events reads the committed event-study aggregates, so it is always present.
    assert len(labels) == 13 and "Events" in labels, labels
    assert "Recommendation Intelligence" in labels
    assert app.tabs[0].label == "Overview"
    notice = app.info[0].value
    assert "authored synthetic fixtures and retained aggregate statistics" in notice
    assert "original comment corpus is excluded" in notice
    overview_text = " ".join(str(m.value) for m in app.tabs[0].markdown)
    assert "Most defensible findings" in " ".join(str(h.value) for h in app.subheader)
    assert "Not Square Enix data" in " ".join(str(c.value) for c in app.caption)
    assert "Sentiment is not behavioural intent" in overview_text
    kinds = set(app.dataframe[0].value["Kind"])
    assert {"Empirical aggregates", "Model-generated", "Heuristic", "Synthetic"} <= kinds
    assert "heuristic: subjective weights, not validated" in " ".join(
        str(h.value) for h in app.subheader
    )


def test_live_inference_can_train_from_explicit_fixture(tmp_path, monkeypatch) -> None:
    """Test software training with authored synthetic examples."""
    from src.ml import inference

    from src.ml.train import train_and_save

    fixture = Path("tests/fixtures/synthetic_audit.csv")
    monkeypatch.setattr(inference, "DEFAULT_AUDIT_PATH", fixture)
    monkeypatch.setattr("src.ml.train.train_and_save",
                        lambda **kwargs: train_and_save(input_path=fixture, **kwargs))
    inference._LIVE_MODEL.clear()
    model_dir, info = inference.ensure_live_model(artifact_dir=tmp_path / "absent")
    try:
        assert model_dir is not None, info
        assert info["source"] == "trained_this_session"
        result = inference.predict_text("Pre-ordering the second it is out", artifact_dir=model_dir)
        assert result["model_name"] != "rules"
        assert 0.0 <= result["actionable_probability"] <= 1.0
    finally:
        inference._LIVE_MODEL.clear()


def test_live_inference_banner_states_the_public_fallback(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    from src.ml import inference

    ensure_live_model = inference.ensure_live_model
    monkeypatch.setattr(inference, "DEFAULT_AUDIT_PATH", tmp_path / "absent.csv")
    monkeypatch.setattr(inference, "ensure_live_model",
                        lambda: ensure_live_model(artifact_dir=tmp_path / "absent-artifacts"))
    inference._LIVE_MODEL.clear()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180).run()
    assert any("rule baseline (fallback)" in str(w.value) for w in app.warning)


def test_comparison_filters_and_aggregate_errors_survive_interaction() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    app.radio(key="comparison_protocol").set_value("Near-duplicate linked groups (classical models)").run()
    assert "embedding" not in app.selectbox(key="paired_reference").options
    app.selectbox(key="paired_reference").select("char_word_svm")
    app.selectbox(key="paired_metric").select("weighted_pr_auc")
    app.select_slider(key="review_budget").set_value(60)
    app.run()
    assert not app.exception
    assert not [e.value for e in app.error if "could not be rendered" in str(e.value)]
    assert any("assumption sensitivity" in str(w.value) for w in app.warning)
