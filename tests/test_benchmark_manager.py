"""BenchmarkManager: event logging, custom metrics and exports."""
from cryptfed.core.benchmark_manager import BenchmarkManager, BenchmarkProfile


def test_custom_metric_survives_evaluation():
    bm = BenchmarkManager()
    bm.register_metric('Update Norm', lambda x: 2 * x, BenchmarkProfile.MODEL_PERFORMANCE,
                       requires=['x'])
    bm.evaluate_custom_metrics('round_end', x=3)
    bm.evaluate_custom_metrics('round_end', x=4)
    # Evaluation used to reset the profile table, which dropped the metric from it.
    assert 'Update Norm' in bm.get_available_metrics()[BenchmarkProfile.MODEL_PERFORMANCE]
    df = bm.get_benchmark_data()
    assert list(df[df.metric == 'Update Norm'].value) == [6.0, 8.0]


def test_orchestrator_evaluates_custom_metrics(test_data):
    import numpy as np
    from cryptfed import CrypTFed
    from conftest import make_clients, make_model

    bm = BenchmarkManager()
    bm.register_metric('Weight Norm', lambda weights: float(np.sqrt(sum((w ** 2).sum() for w in weights))),
                       BenchmarkProfile.MODEL_PERFORMANCE, requires=['weights'])
    bm.register_metric('Clients Seen', lambda clients: len(clients),
                       BenchmarkProfile.MODEL_PERFORMANCE, requires=['clients'])
    bm.register_metric('Final Norm', lambda weights: 1.0, BenchmarkProfile.MODEL_PERFORMANCE,
                       trigger='experiment_end', requires=['weights'])
    CrypTFed(model_fn=make_model, clients=make_clients(3), test_data=test_data, use_fhe=False,
             num_rounds=2, benchmark_manager=bm).run()
    df = bm.get_benchmark_data()
    assert list(df[df.metric == 'Weight Norm']['round']) == [1, 2]
    assert list(df[df.metric == 'Clients Seen'].value) == [3.0, 3.0]
    assert len(df[df.metric == 'Final Norm']) == 1
