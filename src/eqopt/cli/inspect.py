"""Inspect an optimization history in a local, standalone HTML dashboard."""

import argparse
import webbrowser
import json
import math
from pathlib import Path


def write_inspection_html(state_path, output_path=None):
    """Build an offline report from a trusted OptimizationState checkpoint."""
    from plotly.offline import get_plotlyjs
    import torch

    state_path = Path(state_path)
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    history = _inspection_history(state)
    output_path = Path(output_path) if output_path is not None else state_path.with_suffix(".html")
    if output_path.resolve() == state_path.resolve():
        raise ValueError("HTML output must not overwrite the checkpoint.")
    payload = json.dumps(history, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("inspection.html").read_text()
    html = template.replace("__HISTORY_DATA__", payload)
    html = html.replace("__PLOTLY_SCRIPT__", get_plotlyjs())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, help="Trusted opt_state.pt optimization checkpoint.")
    parser.add_argument("--output", type=Path, help="HTML destination (default: beside the checkpoint).")
    parser.add_argument("--no-open", action="store_true", help="Generate HTML without opening it.")
    args = parser.parse_args(argv)
    output = write_inspection_html(args.state, args.output)
    print(f"Wrote inspection dashboard to {output}")
    if not args.no_open:
        webbrowser.open(output.resolve().as_uri())
    return 0


def _inspection_history(state):
    """Adapt saved numerical state into dashboard data, without model evaluation."""
    config = state['config']
    options = {
        name: config[name] if isinstance(config, dict) else getattr(config, name)
        for name in ('stable_weight', 'unstable_weight', 'relu_margin', 'loss_type', 'huber_beta')
    }
    history = state['history']
    if not history['iepoch']:
        raise ValueError("Optimization state contains no history records.")
    metadata = state.get('equilibrium_metadata', [])
    if not metadata:
        raise ValueError("Optimization state contains no per-equilibrium history.")
    by_index = {eq['index']: eq for eq in metadata}
    snapshots = []
    for i, epoch in enumerate(history['iepoch']):
        records = []
        for point in history['equilibrium_records'][i]:
            record = dict(point)
            record.update(_error_metrics(point['stable_loss'], point['unstable_loss'], options))
            record['phase_losses'] = _phase_losses(point, by_index[point['index']], options)
            records.append(record)
        snapshots.append({
            'epoch': epoch,
            **{key: history[key][i] for key in (
                'stable_loss', 'unstable_loss', 'regularization_loss', 'weighted_total_loss',
                'data_error', 'stable_error', 'unstable_error', 'learning_rates',
            )},
            'equilibria': records,
        })
    return _json_safe({'version': 1, 'options': options, 'equilibria': metadata, 'records': snapshots})


def _error_metrics(stable, unstable, options):
    errors = {'stable_error': stable, 'unstable_error': unstable,
              'data_error': options['stable_weight'] * stable + options['unstable_weight'] * unstable}
    if options['loss_type'] == 'squared':
        return {key: math.sqrt(value) for key, value in errors.items()}
    return errors


def _phase_losses(record, metadata, options):
    """Reconstruct inspection-only penalties from the saved signed grand potentials."""
    penalties = {}
    for phase, phi in record['phi'].items():
        if phi is None or not math.isfinite(phi):
            penalties[phase] = None
            continue
        stable = phase in metadata['stable_phase_ids']
        residual = abs(phi) if stable else max(0., options['relu_margin'] - phi)
        if options['loss_type'] == 'squared':
            penalty = residual ** 2
        else:
            beta = options['huber_beta']
            penalty = residual - beta / 2 if residual >= beta else residual ** 2 / (2 * beta)
        penalties[phase] = penalty * (metadata['phases'].count(phase) if stable else 1)
    return penalties


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
