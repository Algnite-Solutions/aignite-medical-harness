"""Installed CLI for offline configuration and preflight, with safe JSON output."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .config import REGISTRY, RegressionError, Site
from .inputs import FORBIDDEN, no_symlinks, read_json, verify_inputs

DEFAULT_ENABLED = {'mimic-cdm', 'mimic-cxr', 'pathvqa'}


def default_site():
    return Site.model_validate({'schema': 'ama-regression-site-v1', 'benchmarks': {
        name: {'enabled': name in DEFAULT_ENABLED,
               **({'view': 'interactive'} if name == 'mimic-cdm' else {})}
        for name in REGISTRY}})


def selected_names(names):
    if names and (len(names) != len(set(names)) or set(names) - REGISTRY.keys()):
        raise RegressionError('benchmark_selection_invalid')
    return names or list(REGISTRY)


def report(stage, suite, rows):
    return {'schema': 'ama-regression-report-v1', 'stage': stage, 'suite': suite,
            'acceptance': 'not_run', 'remote_readiness': 'not_checked', 'storage_mode': 'nas_readonly_reference', 'benchmarks': rows}


def list_benchmarks(site, suite='sample', names=None):
    rows = []
    for name in selected_names(names):
        entry = site.benchmarks.get(name)
        rows.append({'benchmark': name, 'registered': True,
                     'enabled': bool(entry and entry.enabled),
                     'scope_configured': bool(entry and getattr(entry, suite)),
                     'scorer': REGISTRY[name].scorer,
                     'requires_vision': REGISTRY[name].vision,
                     'requires_tools': REGISTRY[name].tools,
                     'tool_names': list(REGISTRY[name].tool_names),
                     'registered_version': getattr(REGISTRY[name], suite + '_version'),
                     'expected_episodes': getattr(REGISTRY[name], suite + '_count'),
                     'sample_exception': REGISTRY[name].sample_exception,
                     'unavailable': REGISTRY[name].unavailable})
    return report('registration', suite, rows)


def local_path(value, base):
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def check(site, *, suite='sample', names=None, base=Path('.'), execution_file=None):
    if suite not in {'sample', 'full'}:
        raise RegressionError('suite_invalid')
    from .layout import resolve_scope, resource_base
    base = resource_base(site, base)
    execution = model = None
    enabled_selected = any(site.benchmarks.get(name) and site.benchmarks[name].enabled
                           for name in selected_names(names))
    if site.schema_name == 'ama-regression-site-v2' and execution_file is not None and enabled_selected:
        from .execution import ExecutionConfig
        execution_file = Path(execution_file).absolute()
        execution = ExecutionConfig.model_validate(read_json(execution_file))
        model = read_json(local_path(execution.model_config_file, execution_file.parent))['models'][execution.model]
    rows = []
    for name in selected_names(names):
        entry = site.benchmarks.get(name)
        row = {'benchmark': name, 'status': 'disabled'}
        rows.append(row)
        if entry is None or not entry.enabled:
            continue  # No filesystem, model, network or tool access for disabled tasks.
        row.update(status='blocked', category='scope_not_configured')
        scope = getattr(entry, suite)
        if scope is None and not site.nas_root:
            continue
        try:
            scope = resolve_scope(site, base, name, suite)
            if site.schema_name == 'ama-regression-site-v2':
                if execution is None:
                    raise RegressionError('execution_config_required')
                from .inference import capability_issues, inference_identity, resolve_inference
                resolved = resolve_inference(site, name, model, thinking_adapter=execution.thinking_adapter)
                row['inference'] = inference_identity(resolved)
            inputs = local_path(scope.inputs.directory, base)
            evaluation = local_path(scope.evaluation.directory, base)
            # Lexical comparison only: never resolve, stat, traverse or open evaluation.
            if os.path.abspath(evaluation) != os.path.abspath(inputs.parent / 'evaluation'):
                raise RegressionError('resource_layout_invalid')
            counts = verify_inputs(inputs, lock_sha256=scope.inputs.lock_sha256, benchmark=name,
                                   suite=suite, version=scope.version, scorer=scope.scorer,
                                   artifact_root=local_path(scope.inputs.artifact_root, base) if scope.inputs.artifact_root else None)
            row.update(input_status='verified', evaluation_status='not_checked', **counts)
            issues = []
            if site.schema_name == 'ama-regression-site-v2':
                issues.extend(capability_issues(name, execution.model_capabilities))
            elif scope.model is None:
                issues.append('model_not_configured')
            else:
                required = [getattr(scope.model, capability) for capability in ('vision', 'tools')
                            if getattr(REGISTRY[name], capability)]
                if False in required:
                    issues.append('model_capability_missing')
                elif None in required:
                    issues.append('model_capability_unverified')
            budget = (execution.budgets.get(suite, {}).get(name) if execution else scope.budget)
            if budget is None:
                issues.append('budget_not_configured')
            if REGISTRY[name].tools and (scope.tool_data is None or scope.tool_data.status != 'prepared'):
                issues.append('tool_data_not_prepared')
            row.update(model_status='configured' if execution or scope.model else 'not_configured',
                       budget_status=budget.evidence if budget else 'not_configured',
                       tool_data_status=(scope.tool_data.status if scope.tool_data else 'not_applicable'))
            if issues:
                row.update(category=issues[0], issues=issues)
            else:
                row.update(status='ready', category='input_preflight_only',
                           model_reproducibility='identity_recorded' if not execution and scope.model.identity else 'alias_only')
        except RegressionError as exc:
            row['category'] = exc.category
        except (OSError, ValueError, KeyError, TypeError):
            row['category'] = 'input_data_or_lock_invalid'
    result = report('input_preflight', suite, rows)
    result['summary'] = {status: sum(r['status'] == status for r in rows)
                         for status in ('ready', 'blocked', 'disabled')}
    return result


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise RegressionError('arguments_invalid')


def main(argv=None):
    stage = 'input_preflight'
    try:
        parser = SafeParser(prog='ama regression', description=__doc__)
        sub = parser.add_subparsers(dest='command', required=True, parser_class=SafeParser)
        for name in ('list', 'check'):
            p = sub.add_parser(name)
            p.add_argument('--config', type=Path)
            p.add_argument('--nas-root', type=Path, help='configured NAS root for portable prepared suites')
            p.add_argument('--suite', choices=['sample', 'full'], default='sample')
            p.add_argument('--benchmark', action='append')
            if name == 'check':
                p.add_argument('--execution-config', type=Path, help='model connection and budgets; required for site v2')
        run = sub.add_parser('run', help='isolated standard run → eval with bounded episode workers')
        run.add_argument('--config', required=True, type=Path, help='site input/scoring scopes')
        run.add_argument('--execution-config', required=True, type=Path, help='verified release, model and explicit budgets')
        run.add_argument('--output', required=True, type=Path, help='new private output directory')
        run.add_argument('--suite', choices=['sample', 'full'], default='sample')
        run.add_argument('--concurrency', type=int, help='override configured episode worker limit (1–128)')
        run.add_argument('--baseline', type=Path, help='prior same-scope report for fingerprint comparison')
        assess = sub.add_parser('assess', help='reassess retained records without model or tool calls')
        assess.add_argument('--config', required=True, type=Path, help='original site scopes and locks')
        assess.add_argument('--report', required=True, type=Path, help='original acceptance report to preserve')
        assess.add_argument('--output', required=True, type=Path, help='new assessment output directory')
        p = sub.add_parser('prepare', help='explicit offline preparation; may read targets')
        for name in ('source', 'source-lock'):
            p.add_argument('--' + name, required=True, type=Path)
        p.add_argument('--out', type=Path, help='legacy arbitrary new output directory')
        p.add_argument('--nas-root', type=Path, help='prepare processed/ama-evaluation/BENCHMARK/SUITE')
        p.add_argument('--manifest', type=Path)
        p.add_argument('--source-lock-sha256', help='trusted original cohort digest; required for MIMIC-CDM')
        p.add_argument('--benchmark', choices=list(REGISTRY), required=True)
        p.add_argument('--suite', choices=['sample', 'full'], required=True)
        args = parser.parse_args(argv)
        if args.command == 'assess':
            stage = 'regression_assessment'
            from .execution import reassess_report
            result = reassess_report(args.config, args.report, args.output)
            print(json.dumps({'stage': stage, 'status': result['status'], 'acceptance': result['acceptance'],
                              'model_calls_added': 0, 'report': str(args.output.absolute() / 'report.json')}))
            return 0 if result['status'] == 'passed' else 2
        if args.command == 'run':
            from ..cli import _load_dotenv
            from .execution import execute_suite
            _load_dotenv()
            result = execute_suite(args.config, args.execution_config, args.output,
                                   suite=args.suite, concurrency=args.concurrency, baseline=args.baseline)
            print(json.dumps({'stage': 'regression_acceptance', 'suite': args.suite,
                              'status': result['status'], 'acceptance': result['acceptance'],
                              'report': str(args.output.absolute() / 'report.json')}))
            return 0 if result['status'] == 'passed' else 2
        if args.command == 'prepare':
            stage = 'offline_preparation'
            from .prepare import prepare_bundle
            result = prepare_bundle(source=args.source, out=args.out, nas_root=args.nas_root, source_lock=args.source_lock,
                                    manifest=args.manifest, benchmark=args.benchmark, suite=args.suite,
                                    trusted_source_sha256=args.source_lock_sha256)
        else:
            try:
                if args.config:
                    no_symlinks(args.config)
                    if args.config.name in FORBIDDEN:
                        raise RegressionError('config_invalid')
                site = Site.model_validate(read_json(args.config)) if args.config else default_site()
                if args.nas_root:
                    site.nas_root = str(args.nas_root.absolute())
            except (OSError, ValueError, TypeError):
                raise RegressionError('config_invalid') from None
            if args.command == 'list':
                result = list_benchmarks(site, args.suite, args.benchmark)
            else:
                result = check(site, suite=args.suite, names=args.benchmark,
                               base=args.config.absolute().parent if args.config else Path.cwd(),
                               execution_file=args.execution_config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if any(r.get('status') == 'blocked' for r in result.get('benchmarks', [])) else 0
    except RegressionError as exc:
        category = exc.category
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        category = 'preparation_invalid' if stage == 'offline_preparation' else 'config_invalid'
    print(json.dumps({'schema': 'ama-regression-report-v1', 'stage': stage,
                      'acceptance': 'not_run', 'status': 'blocked', 'category': category}))
    return 2
