"""Connect this algorithm to the shared acceptance suite."""

from pathlib import Path

import pytest

from meds_algorithm.conformance.cases import AlgorithmCase
from everyquery.everyquery import STUB_PROFILES, create_repository
from everyquery.config import EveryQueryConfig

from .e2e import TINY, fitted_codes, prepare_meds_dev_run, run_e2e


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="everyquery",
        create_repository=create_repository,
        # The production defaults and the laptop-scale settings the tests run with.
        configurations=(EveryQueryConfig(), TINY),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param
