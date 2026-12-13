"""EveryQuery settings exposed by this package.

Every default is EveryQuery's own: a field left at ``None`` is not passed to the EveryQuery command line, so
that command's shipped default applies.
"""

from dataclasses import dataclass, field, fields

from meds_algorithm import AlgorithmConfig
from meds_algorithm.serialization import Serializable


@dataclass(frozen=True)
class SamplerConfig(Serializable):
    """Arguments of ``EQ_generate_multitask_sequences``, the sampler of the pretraining query sequences.

    ``None`` keeps EveryQuery's default. The sampler's seed is not a setting: it is the request's seed.
    """

    num_training_examples: int | None = None
    num_bounds: int | None = None
    duration_min: float | None = None
    duration_max: float | None = None
    eventbound_fraction: float | None = None
    eventstart_fraction: float | None = None
    prediction_time_start_fraction: float | None = None
    start_duration_min: float | None = None
    start_duration_max: float | None = None
    min_prediction_times_per_subject: int | None = None
    max_workers: int | None = None
    label_chunk_rows: int | None = None

    def overrides(self) -> list[str]:
        """The ``key=value`` arguments for the fields that are set."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return [f"{key}={value}" for key, value in values.items() if value is not None]


#: EQ_train settings the adapter sets itself; an override would move the run where prediction cannot find it.
_OWNED_TRAIN_KEYS = ("output_dir", "trainer.default_root_dir")


@dataclass(frozen=True)
class EveryQueryConfig(AlgorithmConfig):
    """Settings of the three steps.

    Preprocessing (``EQ_process_data``):

    - ``min_subjects_per_code``, ``min_events_per_subject``: the code and subject filters. The defaults are
      EveryQuery's.
    - ``do_reshard``: re-shard the dataset before tensorizing it.
    - ``n_subjects_per_shard``: the shard size of that re-sharding; ``None`` keeps EveryQuery's 10,000. Every
      MEDS-Transforms stage and pretraining's labeling hold one whole shard, so memory grows with events per
      shard: on an event-dense dataset (HIRID, ~23,000 events per subject) 10,000 subjects is ~200M events and
      runs out of 256 GB. Requires ``do_reshard``.

    Pretraining (``EQ_generate_multitask_sequences``, then ``EQ_train``):

    - ``sampler``: the query-sequence sampler's arguments.
    - ``train_config``: the name of the ``EQ_train`` configuration.
    - ``train_overrides``: Hydra overrides appended to ``EQ_train`` (e.g., ``trainer.max_epochs=5``).
    - ``keep_sequences``: keep the sampled training sequences in the pretrained artifact. Prediction never
      reads them.

    Prediction (``EQ_predict_multitask``):

    - ``device``: ``cpu``, ``cuda``, ``cuda:N`` or ``mps``; ``None`` uses CUDA when it is available.
    - ``precision``: the Lightning precision.
    - ``batch_size``: ``None`` keeps EveryQuery's default.
    """

    min_subjects_per_code: int = 1000
    min_events_per_subject: int = 10
    do_reshard: bool = False
    n_subjects_per_shard: int | None = None
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    train_config: str = "conditional_multitask_ar_config"
    train_overrides: tuple[str, ...] = ()
    keep_sequences: bool = False
    device: str | None = None
    precision: str = "bf16-mixed"
    batch_size: int | None = None

    def validate(self) -> None:
        super().validate()
        if self.min_subjects_per_code < 1 or self.min_events_per_subject < 1:
            raise ValueError("min_subjects_per_code and min_events_per_subject must be positive")
        if not self.train_config.strip():
            raise ValueError("train_config must name an EQ_train configuration")
        if any("=" not in override for override in self.train_overrides):
            raise ValueError("train_overrides must be key=value Hydra overrides")
        owned = [o for o in self.train_overrides if o.split("=", 1)[0].lstrip("+~") in _OWNED_TRAIN_KEYS]
        if owned:
            raise ValueError(
                f"train_overrides may not set {owned}: the pretrained artifact's layout (its run/ directory) "
                "is fixed so that prediction can load it"
            )
        if self.n_subjects_per_shard is not None:
            if not self.do_reshard:
                raise ValueError("n_subjects_per_shard needs do_reshard: true")
            if self.n_subjects_per_shard < 1:
                raise ValueError("n_subjects_per_shard must be positive")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive")
