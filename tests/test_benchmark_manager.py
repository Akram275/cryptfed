"""BenchmarkManager: event logging, custom metrics and exports."""

from cryptfed.core.benchmark_manager import BenchmarkManager, BenchmarkProfile


def test_custom_metric_survives_evaluation():
    bm = BenchmarkManager()
    bm.register_metric('Update Norm', lambda x: 2 * x, BenchmarkProfile.MODEL_PERFORMANCE, requires=['x'])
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
    bm.register_metric(
        'Weight Norm',
        lambda weights: float(np.sqrt(sum((w**2).sum() for w in weights))),
        BenchmarkProfile.MODEL_PERFORMANCE,
        requires=['weights'],
    )
    bm.register_metric(
        'Clients Seen', lambda clients: len(clients), BenchmarkProfile.MODEL_PERFORMANCE, requires=['clients']
    )
    bm.register_metric(
        'Final Norm',
        lambda weights: 1.0,
        BenchmarkProfile.MODEL_PERFORMANCE,
        trigger='experiment_end',
        requires=['weights'],
    )
    CrypTFed(
        model_fn=make_model,
        clients=make_clients(3),
        test_data=test_data,
        use_fhe=False,
        num_rounds=2,
        benchmark_manager=bm,
    ).run()
    df = bm.get_benchmark_data()
    assert list(df[df.metric == 'Weight Norm']['round']) == [1, 2]
    assert list(df[df.metric == 'Clients Seen'].value) == [3.0, 3.0]
    assert len(df[df.metric == 'Final Norm']) == 1


def test_export_to_csv_creates_directories_and_returns_path(tmp_path):
    import pandas as pd

    bm = BenchmarkManager()
    bm.set_round(1)
    bm.log_event('c0', 'Encryption Time', 0.5, unit='seconds', tags={'scheme': 'ckks'})
    path = bm.export_to_csv(tmp_path / 'nested' / 'dir' / 'run.csv')
    assert path == tmp_path / 'nested' / 'dir' / 'run.csv' and path.exists()
    df = pd.read_csv(path)
    assert list(df.columns) == BenchmarkManager.CORE_COLUMNS + ['scheme']
    pd.Timestamp(df.timestamp[0])  # ISO 8601 parses back


def test_export_to_csv_without_data_returns_none(tmp_path):
    assert BenchmarkManager().export_to_csv(tmp_path / 'x.csv') is None
    assert not (tmp_path / 'x.csv').exists()


def _two_round_log():
    bm = BenchmarkManager()
    bm.log_event('Session', 'Key Generation Time', 2.0, unit='seconds')
    for r in (1, 2):
        bm.set_round(r)
        for c, t in (('c0', 1.0), ('c1', 3.0)):
            bm.log_event(c, 'Encryption Time', t * r, unit='seconds')
        bm.log_event('Evaluation', 'Model Accuracy', 50.0 + r, unit='%')
    return bm


def test_summarize_and_per_round():
    bm = _two_round_log()
    summary = bm.summarize().set_index('metric')
    enc = summary.loc['Encryption Time']
    assert (enc['count'], enc['mean'], enc['max'], enc['sum'], enc['unit']) == (4, 3.0, 6.0, 12.0, 'seconds')
    per_client = bm.summarize(by=['metric', 'component_id'])
    assert len(per_client[per_client.metric == 'Encryption Time']) == 2

    rounds = bm.per_round()
    assert list(rounds['round']) == [0, 1, 2]
    assert list(rounds['Model Accuracy'][1:]) == [51.0, 52.0]
    assert list(bm.per_round('sum')['Encryption Time'][1:]) == [4.0, 8.0]


def test_summary_and_round_exports(tmp_path):
    import pandas as pd

    bm = _two_round_log()
    s = bm.export_summary_csv(tmp_path / 'out' / 'summary.csv')
    r = bm.export_rounds_csv(tmp_path / 'out' / 'rounds.csv', agg='sum')
    assert set(pd.read_csv(s).metric) == {'Key Generation Time', 'Encryption Time', 'Model Accuracy'}
    assert list(pd.read_csv(r)['Encryption Time'].dropna()) == [4.0, 8.0]
    assert BenchmarkManager().export_summary_csv(tmp_path / 'none.csv') is None


def test_log_event_drops_non_numeric_values_and_keeps_core_columns():
    import numpy as np

    bm = BenchmarkManager()
    bm.log_event('c0', 'Model Loss', None)
    bm.log_event('c0', 'Model Loss', 'n/a')
    bm.log_event('c0', 'Model Loss', np.float32(0.25), tags={'round': 'x', 'scheme': 'bfv'})
    df = bm.get_benchmark_data()
    assert len(df) == 1
    row = df.iloc[0]
    assert (row['round'], row['tag_round'], row['scheme'], row['value']) == (0, 'x', 'bfv', 0.25)


def test_profiles_match_names_and_suffixes_only():
    P = BenchmarkProfile
    bm = BenchmarkManager([P.FHE_BANDWIDTH])
    assert bm.profiles_of('Round Time') == {P.FHE_COMPUTATION}
    assert bm.profiles_of('Krum Aggregation Time') == {P.FHE_COMPUTATION}
    assert bm.profiles_of('final accuracy') == {P.MODEL_PERFORMANCE}
    assert bm.profiles_of('Krum Selected Client') == set()
    assert bm.profiles_of('Key Share Distribution Bytes') == {P.FHE_BANDWIDTH}
    for name in ('Round Time', 'Krum Selected Client', 'Network Transfer Size'):
        bm.log_event('s', name, 1.0)
    assert list(bm.get_benchmark_data().metric) == ['Network Transfer Size']


def test_filter_profile_uses_the_same_rule():
    bm = BenchmarkManager()
    for name in ('Krum Aggregation Time', 'Model Accuracy', 'Krum Selected Client'):
        bm.log_event('s', name, 1.0)
    df = bm.get_benchmark_data(BenchmarkProfile.FHE_COMPUTATION)
    assert list(df.metric) == ['Krum Aggregation Time']
    assert len(bm.get_benchmark_data()) == 3


def test_clear_keeps_registered_metrics():
    bm = _two_round_log()
    bm.register_metric('One', lambda: 1.0, BenchmarkProfile.MODEL_PERFORMANCE)
    bm.clear()
    assert bm.get_benchmark_data().empty and bm.current_round == 0
    bm.evaluate_custom_metrics('round_end')
    assert list(bm.get_benchmark_data().metric) == ['One']


def test_importing_the_manager_does_not_import_matplotlib():
    import subprocess
    import sys

    code = "import sys, cryptfed.core.benchmark_manager; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == 'False'


def _plots(bm):
    return {
        'time_series': lambda p: bm.plot_time_series('Encryption Time', save_path=p),
        'round_box': lambda p: bm.plot_round_comparison('Encryption Time', save_path=p),
        'round_line': lambda p: bm.plot_round_comparison('Model Accuracy', save_path=p),
        'bar': lambda p: bm.plot_profile_summary(BenchmarkProfile.FHE_COMPUTATION, save_path=p),
        'correlation': lambda p: bm.plot_correlation_matrix(save_path=p),
    }


def test_plots_save_into_new_folders_and_return_the_path(tmp_path):
    import matplotlib

    matplotlib.use('Agg')
    bm = _two_round_log()
    for name, plot in _plots(bm).items():
        target = tmp_path / 'figs' / f'{name}.png'
        assert plot(target) == target and target.stat().st_size > 0, name


def test_plots_return_open_figures_and_leave_global_style_alone():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    grid = plt.rcParams['axes.grid']
    bm = _two_round_log()
    for name, plot in _plots(bm).items():
        fig = plot(None)
        assert isinstance(fig, matplotlib.figure.Figure), name
        plt.close(fig)
    assert plt.rcParams['axes.grid'] == grid
    assert BenchmarkManager().plot_time_series('Encryption Time') is None


def test_radar_summary_has_a_single_polar_axes():
    import matplotlib

    matplotlib.use('Agg')
    bm = _two_round_log()
    bm.log_event('Server', 'Refresh Time', 1.0)
    fig = bm.plot_profile_summary(BenchmarkProfile.FHE_COMPUTATION, plot_type='radar')
    assert [a.name for a in fig.axes] == ['polar']


def test_final_accuracy_uses_the_same_unit_as_model_accuracy(test_data, tmp_path):
    from cryptfed import CrypTFed
    from conftest import make_clients, make_model

    orch = CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=test_data, use_fhe=False, num_rounds=1)
    orch.run()
    orch.evaluate_and_export(str(tmp_path / 'run.csv'))
    assert {p.name for p in tmp_path.iterdir()} == {'run.csv', 'run_summary.csv', 'run_rounds.csv'}
    df = orch.server.benchmark_manager.get_benchmark_data().set_index('metric')
    assert df.loc['Final Accuracy', 'unit'] == df.loc['Model Accuracy', 'unit'] == '%'
    assert abs(df.loc['Final Accuracy', 'value'] - df.loc['Model Accuracy', 'value']) < 1e-6
