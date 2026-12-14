"""Benchmark log of a federated session.

The server owns one BenchmarkManager, and the clients, aggregators and the
orchestrator write timestamped events to it (key generation, encryption and
aggregation times, upload sizes, accuracy, ...). Each event carries the
round it happened in, the component that logged it (a client id, 'Server',
'Session', ...), the metric name, a value and a unit.

After a session the log can be read as a DataFrame (get_benchmark_data),
reduced to per-metric statistics (summarize) or to one row per round
(per_round), written to CSV (export_to_csv, export_all) and plotted.
"""

import logging
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd


def _pyplot():
    """Import matplotlib only when a plot is drawn (it is slow to import)."""
    import matplotlib.pyplot as plt

    return plt


def _seaborn():
    """Return seaborn if it is installed, else None (plots fall back to matplotlib)."""
    try:
        import seaborn as sns
    except ImportError:
        return None
    return sns


class BenchmarkProfile(Enum):
    """Groups of metrics. Only the metrics of the active profiles are logged."""

    FHE_COMPUTATION = auto()  # encryption/decryption/homomorphic times
    FHE_BANDWIDTH = auto()  # ciphertext and key sizes, network transfer
    MODEL_PERFORMANCE = auto()  # accuracy, loss, convergence
    MEMORY_USAGE = auto()  # memory consumption
    ALL = auto()  # enable all metrics


class BenchmarkManager:
    """Collects benchmark events and provides export and plotting helpers.

    profiles selects which metrics are logged (default: all of them). Custom
    metrics registered with register_metric() are computed by the
    orchestrator at the end of each round or of the session. Plots use
    seaborn when it is installed and plain matplotlib otherwise.

    Example::

        bm = orchestrator.server.benchmark_manager
        bm.summarize()                      # one row per metric
        bm.export_all('results/run.csv')    # run.csv, run_summary.csv, run_rounds.csv
    """

    def __init__(self, profiles: Optional[List[BenchmarkProfile]] = None):
        self.logs: List[Dict] = []
        self.current_round: int = 0
        self.custom_metrics: Dict[str, Dict] = {}
        self.active_profiles: Set[BenchmarkProfile] = {BenchmarkProfile.ALL} if profiles is None else set(profiles)
        self.logger = logging.getLogger(__name__)

        # Metric names of each profile. A metric may belong to several
        # profiles; metrics matched by none are only logged under ALL.
        self.profile_metrics: Dict[BenchmarkProfile, Set[str]] = {
            BenchmarkProfile.FHE_COMPUTATION: {
                'Encryption Time',
                'Decryption Time',
                'Homomorphic Operation Time',
                'Key Generation Time',
                'Context Generation Time',
                'Setup Time',
                'Refresh Time',
                'Aggregation Compile Time',
                'Round Time',
            },
            BenchmarkProfile.FHE_BANDWIDTH: {
                'Ciphertext Size',
                'Public Key Size',
                'Private Key Size',
                'Evaluation Key Size',
                'Network Transfer Size',
                'Key Share Distribution Bytes',
            },
            BenchmarkProfile.MODEL_PERFORMANCE: {
                'Model Accuracy',
                'Final Accuracy',
                'Model Loss',
                'Training Time',
                'Local Train Time',
                'Convergence Rate',
                'Client Update Size',
            },
            BenchmarkProfile.MEMORY_USAGE: {
                'Peak Memory Usage',
                'Average Memory Usage',
                'Memory Growth Rate',
                'Garbage Collection Time',
            },
        }
        self.logger.info(f"BenchmarkManager initialized with profiles: {[p.name for p in self.active_profiles]}")

    def register_metric(
        self,
        name: str,
        fn: Callable,
        profile: BenchmarkProfile,
        trigger: str = 'round_end',
        unit: str = '',
        requires: Optional[List[str]] = None,
        **kwargs,
    ):
        """Register a custom metric function to be evaluated automatically.

        The orchestrator calls evaluate_custom_metrics('round_end', ...) after
        every round with round_num and clients (the round's participants),
        plus model, weights (decrypted global weights), accuracy and loss
        when test data was given. After the last round it calls
        evaluate_custom_metrics('experiment_end', ...) with round_num, model
        and weights. A metric whose required arguments are missing is skipped
        with a warning.

        Args:
            name: The name of the metric (used in plots and exports)
            fn: The metric function that computes the value
            profile: Which benchmark profile this metric belongs to
            trigger: When to evaluate ('round_end' or 'experiment_end')
            unit: Optional unit for the metric value
            requires: Names of the arguments above that fn takes
            **kwargs: Additional static arguments to pass to the metric function

        Example::

            bm.register_metric('Weight Norm',
                               lambda weights: sum(float((w ** 2).sum()) for w in weights) ** 0.5,
                               BenchmarkProfile.MODEL_PERFORMANCE, requires=['weights'])
        """
        if name in self.custom_metrics:
            self.logger.warning(f"Overwriting existing metric: {name}")

        self.custom_metrics[name] = {
            'function': fn,
            'profile': profile,
            'trigger': trigger,
            'unit': unit,
            'requires': requires or [],
            'static_args': kwargs,
        }
        # Add to profile metrics mapping
        if profile not in self.profile_metrics:
            self.profile_metrics[profile] = set()
        self.profile_metrics[profile].add(name)

        self.logger.info(f"Registered custom metric: {name} for profile {profile.name}")

    def evaluate_custom_metrics(self, trigger: str, **kwargs):
        """Evaluate all custom metrics that match the given trigger.

        Args:
            trigger: The trigger event ('round_end', 'experiment_end', etc.)
            **kwargs: Arguments available to the metric functions
        """
        for name, metric in self.custom_metrics.items():
            if metric['trigger'] != trigger:
                continue

            # Check if we have all required arguments
            if not all(req in kwargs for req in metric['requires']):
                missing = [req for req in metric['requires'] if req not in kwargs]
                self.logger.warning(f"Skipping metric {name}, missing args: {missing}")
                continue

            try:
                # Prepare arguments for the metric function
                fn_kwargs = {k: kwargs[k] for k in metric['requires']}
                fn_kwargs.update(metric['static_args'])

                # Evaluate the metric
                value = metric['function'](**fn_kwargs)
                self.log_event('custom', name, value, metric['unit'])
            except Exception as e:
                self.logger.warning(f"Failed to evaluate metric {name}: {str(e)}")

    # ---- basic operations -------------------------------------------------
    def set_round(self, round_num: int):
        """Tag the events logged from now on with this round number."""
        self.current_round = int(round_num)

    def clear(self):
        """Drop every logged event and go back to round 0.

        Profiles and registered custom metrics are kept, so one manager can
        be reused across several sessions (export between them).
        """
        self.logs = []
        self.current_round = 0

    #: Name endings that place a metric in a profile without listing it,
    #: e.g. every aggregator's '<Rule> Aggregation Time'.
    PROFILE_SUFFIXES = {
        ' aggregation time': BenchmarkProfile.FHE_COMPUTATION,
        ' size': BenchmarkProfile.FHE_BANDWIDTH,
        ' bytes': BenchmarkProfile.FHE_BANDWIDTH,
        ' memory usage': BenchmarkProfile.MEMORY_USAGE,
    }

    def profiles_of(self, metric_name: str) -> Set[BenchmarkProfile]:
        """Return the profiles a metric belongs to (case-insensitive).

        A metric belongs to a profile when it is listed in profile_metrics
        (registered custom metrics included) or when its name ends with one
        of PROFILE_SUFFIXES.
        """
        name = metric_name.lower()
        found = {profile for profile, names in self.profile_metrics.items() if name in {n.lower() for n in names}}
        found.update(profile for suffix, profile in self.PROFILE_SUFFIXES.items() if name.endswith(suffix))
        return found

    def should_log_metric(self, metric_name: str) -> bool:
        """Return True if the metric belongs to an active profile."""
        if BenchmarkProfile.ALL in self.active_profiles:
            return True
        return bool(self.profiles_of(metric_name) & self.active_profiles)

    def log_event(
        self, component_id: str, metric_name: str, value: float, unit: str = '', tags: Optional[Dict[str, str]] = None
    ):
        """Record a timestamped metric event (if enabled by profile).

        value must convert to float; anything else (None, a string) is
        dropped with a warning so that a faulty metric never stops a training
        run. tags are extra columns used to group events; a tag named like a
        core column (round, metric, ...) is stored as 'tag_<name>' instead of
        overwriting it.
        """
        if not self.should_log_metric(metric_name):
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            self.logger.warning(f"Dropping non-numeric value {value!r} for metric {metric_name}")
            return

        entry = {
            'timestamp': datetime.now(),
            'round': self.current_round,
            'component_id': component_id,
            'metric': metric_name,
            'value': value,
            'unit': unit or '',
        }
        for key, tag in (tags or {}).items():
            entry[f'tag_{key}' if key in entry else key] = tag

        self.logs.append(entry)

    # ---- introspection & export -------------------------------------------
    def get_available_metrics(self) -> Dict[BenchmarkProfile, Set[str]]:
        """Return a copy of the metric names listed for each profile."""
        return {k: set(v) for k, v in self.profile_metrics.items()}

    def get_active_profiles(self) -> Set[BenchmarkProfile]:
        """Return the profiles whose metrics are logged."""
        return set(self.active_profiles)

    def add_profile(self, profile: BenchmarkProfile):
        """Start logging the metrics of profile as well."""
        self.active_profiles.add(profile)
        self.logger.info(f"Added benchmark profile: {profile.name}")

    def remove_profile(self, profile: BenchmarkProfile):
        """Stop logging the metrics of profile (ALL cannot be removed)."""
        if profile in self.active_profiles and profile != BenchmarkProfile.ALL:
            self.active_profiles.remove(profile)
            self.logger.info(f"Removed benchmark profile: {profile.name}")

    def get_benchmark_data(self, filter_profile: Optional[BenchmarkProfile] = None) -> pd.DataFrame:
        """Return the event log as a DataFrame, one row per event.

        With filter_profile only the metrics of that profile are kept (see
        profiles_of). An empty DataFrame is returned when nothing was logged.
        """
        if not self.logs:
            return pd.DataFrame()
        df = pd.DataFrame(self.logs)
        if filter_profile and filter_profile != BenchmarkProfile.ALL:
            keep = df['metric'].map(lambda m: filter_profile in self.profiles_of(m))
            df = df[keep]
        return df

    #: Column order of the event table: the fixed fields first, then any tags.
    CORE_COLUMNS = ['timestamp', 'round', 'component_id', 'metric', 'value', 'unit']

    @staticmethod
    def _prepare_path(filepath: Union[str, Path]) -> Path:
        """Return filepath as a Path, creating its parent directory if needed."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def export_to_csv(
        self, filepath: Union[str, Path], filter_profile: Optional[BenchmarkProfile] = None
    ) -> Optional[Path]:
        """Write every logged event to a CSV file, one row per event.

        Columns are timestamp (ISO 8601), round, component_id, metric, value
        and unit, followed by any tag columns. Missing parent directories are
        created. Returns the path written, or None when there is no data.
        """
        df = self.get_benchmark_data(filter_profile)
        if df.empty:
            self.logger.warning("No benchmark data to export")
            return None
        path = self._prepare_path(filepath)
        extra = [c for c in df.columns if c not in self.CORE_COLUMNS]
        df = df[self.CORE_COLUMNS + extra].copy()
        df['timestamp'] = pd.to_datetime(df['timestamp']).map(lambda t: t.isoformat())
        df.to_csv(path, index=False)
        self.logger.info(f"Exported benchmark data to {path}")
        return path

    def summarize(
        self, by: Union[str, List[str]] = 'metric', filter_profile: Optional[BenchmarkProfile] = None
    ) -> pd.DataFrame:
        """Return count, mean, std, min, max and total of each metric.

        by groups the events, for example 'metric' (the default) or
        ['metric', 'component_id'] for one row per client and metric. The
        unit column is kept.
        """
        df = self.get_benchmark_data(filter_profile)
        if df.empty:
            return pd.DataFrame()
        keys = [by] if isinstance(by, str) else list(by)
        stats = df.groupby(keys)['value'].agg(['count', 'mean', 'std', 'min', 'max', 'sum'])
        units = df.groupby(keys)['unit'].first()
        return stats.join(units).reset_index()

    def per_round(self, agg: str = 'mean', filter_profile: Optional[BenchmarkProfile] = None) -> pd.DataFrame:
        """Return one row per round and one column per metric.

        Each cell aggregates the metric's events of that round with agg
        ('mean', 'sum', 'max', ...). Events logged before the first round
        (key generation, setup) are in round 0.
        """
        df = self.get_benchmark_data(filter_profile)
        if df.empty:
            return pd.DataFrame()
        table = df.pivot_table(index='round', columns='metric', values='value', aggfunc=agg)
        table.columns.name = None
        return table.reset_index()

    def export_summary_csv(
        self,
        filepath: Union[str, Path],
        by: Union[str, List[str]] = 'metric',
        filter_profile: Optional[BenchmarkProfile] = None,
    ) -> Optional[Path]:
        """Write summarize(by) to a CSV file. Returns the path, or None."""
        df = self.summarize(by, filter_profile)
        if df.empty:
            self.logger.warning("No benchmark data to summarize")
            return None
        path = self._prepare_path(filepath)
        df.to_csv(path, index=False)
        return path

    def export_rounds_csv(
        self, filepath: Union[str, Path], agg: str = 'mean', filter_profile: Optional[BenchmarkProfile] = None
    ) -> Optional[Path]:
        """Write per_round(agg) to a CSV file. Returns the path, or None."""
        df = self.per_round(agg, filter_profile)
        if df.empty:
            self.logger.warning("No benchmark data to tabulate per round")
            return None
        path = self._prepare_path(filepath)
        df.to_csv(path, index=False)
        return path

    def export_all(self, filepath: Union[str, Path]) -> Dict[str, Path]:
        """Write the event log and its two summaries next to each other.

        For filepath 'out/run.csv' this writes out/run.csv (every event),
        out/run_summary.csv (summarize()) and out/run_rounds.csv
        (per_round()). Returns the paths written, keyed 'events', 'summary'
        and 'rounds'.
        """
        path = Path(filepath)
        stem = path.with_suffix('')
        written = {
            'events': self.export_to_csv(path),
            'summary': self.export_summary_csv(f'{stem}_summary.csv'),
            'rounds': self.export_rounds_csv(f'{stem}_rounds.csv'),
        }
        return {k: v for k, v in written.items() if v is not None}

    # ---- plotting helpers -------------------------------------------------
    # Each plot is drawn under PLOT_STYLE without changing the global
    # matplotlib settings. With save_path the figure is written (missing
    # folders are created), closed, and the path is returned. Without it the
    # figure is returned open, for plt.show() or further editing. A plot with
    # no data logs a warning and returns None.

    #: matplotlib settings used by every plot.
    PLOT_STYLE = {
        'figure.figsize': (12, 6),
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'lines.linewidth': 1.5,
    }

    def setup_plot_style(self):
        """Return a context manager applying PLOT_STYLE (the global style is untouched)."""
        return _pyplot().rc_context(self.PLOT_STYLE)

    def _finish(self, fig, save_path: Optional[Union[str, Path]]):
        """Save and close fig if save_path is given (returning the path), else return fig."""
        if save_path is None:
            return fig
        path = self._prepare_path(save_path)
        fig.savefig(str(path), bbox_inches='tight', dpi=150)
        _pyplot().close(fig)
        return path

    def plot_time_series(
        self,
        metric_names: Union[str, List[str]],
        components: Optional[List[str]] = None,
        rolling_window: Optional[int] = None,
        save_path: Optional[Union[str, Path]] = None,
    ):
        """Plot metrics against wall-clock time, optionally smoothed by a rolling mean."""
        with self.setup_plot_style():
            plt = _pyplot()
            df = self.get_benchmark_data()
            if df.empty:
                self.logger.warning("No data to plot (time series)")
                return None
            if isinstance(metric_names, str):
                metric_names = [metric_names]

            if components:
                df = df[df['component_id'].isin(components)]

            fig, ax = plt.subplots()
            for metric in metric_names:
                mdf = df[df['metric'] == metric].sort_values('timestamp')
                if mdf.empty:
                    continue
                # Ensure timestamps are datetimes for proper plotting
                x = pd.to_datetime(mdf['timestamp'])
                series = mdf['value']
                if rolling_window and rolling_window > 1:
                    series = series.rolling(rolling_window, min_periods=1).mean()
                y = series.values
                # Plot with square markers and connecting lines for classical look
                ax.plot(x, y, marker='s', linestyle='-', label=f"{metric} ({mdf['unit'].iloc[0]})", markersize=6)

            ax.set_xlabel('Time')
            ax.set_ylabel('Value')
            ax.set_title('Metric Time Series')
            # Only show legend if there are labeled artists (prevents matplotlib warning)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend()
            fig.autofmt_xdate()
            return self._finish(fig, save_path)

    def plot_round_comparison(
        self,
        metric_name: str,
        group_by: str = 'component_id',
        plot_type: str = 'box',
        save_path: Optional[Union[str, Path]] = None,
    ):
        """Plot a metric per round: a box (or violin) per round, or a line of
        round means when plot_type='line' or there is one value per round."""
        with self.setup_plot_style():
            plt = _pyplot()
            df = self.get_benchmark_data()
            if df.empty:
                self.logger.warning("No data to plot (round comparison)")
                return None
            mdf = df[df['metric'] == metric_name]
            if mdf.empty:
                self.logger.warning(f"No data for metric: {metric_name}")
                return None

            fig, ax = plt.subplots()
            # If requested or data contains one sample per round, show a mean-per-round line with markers
            counts = mdf.groupby('round').size()
            use_line = (plot_type == 'line') or (counts.max() <= 1)

            if use_line:
                means = mdf.groupby('round')['value'].mean()
                rounds = list(means.index)
                ax.plot(rounds, means.values, marker='s', linestyle='-', markersize=6)
                ax.set_xticks(rounds)
            else:
                sns = _seaborn()
                if sns is not None:
                    if plot_type == 'violin':
                        sns.violinplot(data=mdf, x='round', y='value', hue=group_by, ax=ax)
                    else:
                        sns.boxplot(data=mdf, x='round', y='value', hue=group_by, ax=ax)
                else:
                    # basic matplotlib boxplots grouped by round
                    grouped = [group['value'].values for _, group in mdf.groupby('round')]
                    labels = [str(r) for r in sorted(mdf['round'].unique())]
                    # boxplot(labels=...) is deprecated since matplotlib 3.9.
                    ax.boxplot(grouped)
                    ax.set_xticklabels(labels)

            ax.set_xlabel('Round')
            ax.set_ylabel(f"{metric_name} ({mdf['unit'].iloc[0] if 'unit' in mdf.columns else ''})")
            ax.set_title(f"{metric_name} Distribution by Round")
            return self._finish(fig, save_path)

    def plot_profile_summary(
        self, profile: BenchmarkProfile, plot_type: str = 'bar', save_path: Optional[Union[str, Path]] = None
    ):
        """Plot the mean (and std) of every metric of a profile as bars or a radar."""
        with self.setup_plot_style():
            plt = _pyplot()
            df = self.get_benchmark_data(profile)
            if df.empty:
                self.logger.warning(f"No data for profile: {profile.name}")
                return None

            summary = df.groupby('metric').agg(mean_value=('value', 'mean'), std_value=('value', 'std')).reset_index()
            radar = plot_type == 'radar' and len(summary) > 2
            # The radar needs polar axes from the start: adding them afterwards
            # left an empty Cartesian frame underneath.
            fig, ax = plt.subplots(subplot_kw={'projection': 'polar'} if radar else {})
            if radar:
                labels = summary['metric'].tolist()
                values = summary['mean_value'].values
                angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False)
                values = np.concatenate((values, [values[0]]))
                angles = np.concatenate((angles, [angles[0]]))
                ax.plot(angles, values)
                ax.fill(angles, values, alpha=0.25)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(labels)
            else:
                ax.bar(summary['metric'], summary['mean_value'], yerr=summary['std_value'])
                plt.xticks(rotation=45, ha='right')

            return self._finish(fig, save_path)

    def plot_correlation_matrix(
        self, profile: Optional[BenchmarkProfile] = None, save_path: Optional[Union[str, Path]] = None
    ):
        """Plot the correlation between metrics, using their per-round means."""
        with self.setup_plot_style():
            plt = _pyplot()
            df = self.get_benchmark_data(profile)
            if df.empty:
                self.logger.warning('No data for correlation plot')
                return None
            # Use round as the aggregation index to ensure metrics collected per round align
            # This increases the chance of having comparable values across metrics for correlation
            if 'round' in df.columns:
                pivot = df.pivot_table(index='round', columns='metric', values='value', aggfunc='mean')
            else:
                pivot = df.pivot_table(index='timestamp', columns='metric', values='value', aggfunc='mean')
            corr = pivot.corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            sns = _seaborn()
            if sns is not None:
                sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
            else:
                im = ax.imshow(corr.values, cmap='coolwarm', aspect='auto')
                fig.colorbar(im, ax=ax)
                ax.set_xticks(range(len(corr.columns)))
                ax.set_xticklabels(corr.columns, rotation=45, ha='right')
                ax.set_yticks(range(len(corr.index)))
                ax.set_yticklabels(corr.index)
                for i in range(len(corr)):
                    for j in range(len(corr)):
                        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', color='k')

            return self._finish(fig, save_path)
