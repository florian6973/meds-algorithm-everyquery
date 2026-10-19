from meds_model_contract import MODEL_PROFILES, ModelRepository
from everyquery.commands import COMMANDS


def test_command_registry_is_exact_selected_dag():
    repository = ModelRepository("zero_shot_materialized", COMMANDS)
    assert tuple(repository.profile_commands) == MODEL_PROFILES["zero_shot_materialized"]
