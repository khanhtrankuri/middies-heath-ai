import pytest
from transformers import EarlyStoppingCallback, TrainerControl, TrainerState

from training.config import load_config
from training.trainer import build_sft_config, build_training_callbacks


def test_full_run_stops_after_two_stalled_evaluations_and_resets_on_improvement(tmp_path):
    config = load_config("training/configs/medical_planner_sft_v2_full.yaml")
    training = config["training"]
    args = build_sft_config(training, str(tmp_path), smoke_test=False)
    assert args.num_train_epochs == 5
    assert args.eval_strategy.value == args.save_strategy.value == "epoch"
    assert args.load_best_model_at_end
    callback = next(c for c in build_training_callbacks(training, smoke_test=False)
                    if isinstance(c, EarlyStoppingCallback))
    state = TrainerState(best_metric=2.0)
    control = TrainerControl()
    callback.on_evaluate(args, state, control, metrics={"eval_loss": 2.1})
    assert not control.should_training_stop
    callback.on_evaluate(args, state, control, metrics={"eval_loss": 1.9})
    assert callback.early_stopping_patience_counter == 0
    state.best_metric = 1.9
    callback.on_evaluate(args, state, control, metrics={"eval_loss": 1.9001})
    assert not control.should_training_stop
    callback.on_evaluate(args, state, control, metrics={"eval_loss": 1.91})
    assert control.should_training_stop


def test_smoke_does_not_early_stop():
    training = load_config("training/configs/medical_planner_sft_v2_full.yaml")["training"]
    assert not any(isinstance(c, EarlyStoppingCallback)
                   for c in build_training_callbacks(training, smoke_test=True))


@pytest.mark.parametrize("override", [
    {"early_stopping_patience": 0},
    {"early_stopping_threshold": -1},
    {"load_best_model_at_end": False},
    {"eval_strategy": "no"},
])
def test_invalid_early_stopping_is_rejected(override):
    training = load_config("training/configs/medical_planner_sft_v2_full.yaml")["training"]
    with pytest.raises(ValueError):
        build_training_callbacks({**training, **override}, smoke_test=False)
