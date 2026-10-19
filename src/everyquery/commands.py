"""Model-owned command implementations for the zero_shot_materialized model profile.

Replace the bodies below. The contract deliberately does not prescribe batching, frameworks, payload
formats, or checkpointing. Keep ``IS_STUB`` true until the rendered end-to-end test runs the real model profile.

Zero-shot: the task-conditioned commands below receive the task itself (``external_task_criteria_file``).
Read the index only through ``meds_model_contract.read_index`` so no label column is ever loaded, and
publish a ``relaxations.yaml`` (``meds_model_contract.RelaxationLedger``). See SPEC.md section 3.1 and the
recommended encode -> infer -> decode shape in docs/IMPLEMENTATION_GUIDE.md.
"""

from pathlib import Path

from meds_model_contract import ArtifactType, Command, CommandName, TaskSpec, measured_artifact

IS_STUB = True


class StubCommand(Command):
    artifact_type: ArtifactType
    output_argument: str
    task_conditioned = False

    def resolve_output(self, arguments):
        return arguments.get(self.output_argument)

    def run(self, arguments):
        output = self.resolve_output(arguments)
        if output is None:
            raise ValueError(f"{self.name.value} requires {self.output_argument}=<path>")
        task = None
        if self.task_conditioned:
            # Validate the task before any expensive work; its digest binds this artifact to the task.
            task = TaskSpec.from_arguments(arguments)
        with measured_artifact(
            Path(output),
            artifact_type=self.artifact_type.value,
            command=self.name.value,
            producer=f"everyquery.commands.{type(self).__name__}",
            payload_format="stub/v1",
            external_predicates_file=arguments.get("external_predicates_file"),
            inputs=None if task is None else {"task": task.provenance()},
            semantics_digest=None if task is None else task.semantics_digest(),
            overwrite=bool(arguments.get("do_overwrite", False)),
        ):
            raise NotImplementedError(
                f"Implement {type(self).__name__}.run in src/everyquery/commands.py"
            )



class PreprocessData(StubCommand):
    name = CommandName.preprocess_data
    artifact_type = ArtifactType.patients
    output_argument = "output_data_dir"



class Pretrain(StubCommand):
    name = CommandName.pretrain
    artifact_type = ArtifactType.pretrained_model
    output_argument = "output_pretrained_model_dir"



class Infer(StubCommand):
    name = CommandName.infer
    artifact_type = ArtifactType.inference
    output_argument = "output_inference_subdir"
    # encode + model inference: publishes the encoded target, relaxations.yaml, and raw model outputs.
    task_conditioned = True

    def resolve_output(self, arguments):
        if arguments.get("input_data_dir") and arguments.get(self.output_argument):
            return Path(arguments["input_data_dir"]) / arguments[self.output_argument]
        return None



class Predict(StubCommand):
    name = CommandName.predict
    artifact_type = ArtifactType.predictions
    output_argument = "output_predictions_dir"
    # decode only; reject an inference artifact whose semantics_digest differs from this task's.
    task_conditioned = True


COMMANDS = {
    CommandName.preprocess_data: PreprocessData,
    CommandName.pretrain: Pretrain,
    CommandName.infer: Infer,
    CommandName.predict: Predict,
}
