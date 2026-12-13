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
