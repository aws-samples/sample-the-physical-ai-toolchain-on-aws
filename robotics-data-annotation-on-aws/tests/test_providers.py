"""Registry + mock-provider conformance tests."""
import annotation.providers  # noqa: F401  (registers mocks on import)
from annotation.providers.registry import available, get

from tests.conformance import check_captioner, check_rewarder, check_segmenter


def test_mocks_registered():
    assert "mock" in available("segmenter")
    assert "mock" in available("captioner")
    assert "mock-outcome" in available("rewarder")
    assert "mock-process" in available("rewarder")


def test_unknown_provider_raises():
    try:
        get("segmenter", "does-not-exist")
    except KeyError as e:
        assert "does-not-exist" in str(e)
    else:
        raise AssertionError("expected KeyError for unknown provider")


def test_mock_segmenter_conformance():
    check_segmenter(get("segmenter", "mock"))


def test_mock_captioner_conformance():
    check_captioner(get("captioner", "mock"))


def test_mock_outcome_rewarder_conformance():
    check_rewarder(get("rewarder", "mock-outcome"))


def test_mock_process_rewarder_conformance():
    check_rewarder(get("rewarder", "mock-process"))
