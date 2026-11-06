"""Ephemeral chat display: whitelisted, redacted, terminal-safe and bounded.

This module never writes a display log or changes model/audit content. The parent
chat transcript (including its full tool returns) is a separate existing surface.
"""
from __future__ import annotations

import json
import unicodedata

CODE_LIMIT = 16 * 1024
TEXT_LIMIT = 4 * 1024
PATH_LIMIT = 1024
EVENT_LIMIT = 24 * 1024

# Unknown payload fields never reach a display callback. No reasoning/raw response
# objects, model configurations, credentials, or arbitrary runtime state allowed.
FIELDS = {
    'stage': {'stage', 'path', 'audit'},
    'model_request': {'call', 'model_calls_limit', 'calls_remaining', 'executions_remaining', 'seconds_remaining', 'audit'},
    'model_response': {'text', 'audit'},
    'model_retry': {'call', 'category', 'transport_error', 'http_status', 'retryable', 'status',
                    'retry', 'retry_limit', 'delay_seconds', 'calls_remaining', 'usage_unknown', 'audit'},
    'model_error': {'call', 'category', 'transport_error', 'http_status', 'retryable', 'status',
                    'retry', 'retry_limit', 'calls_remaining', 'usage_unknown', 'audit'},
    'tool_request': {'tool', 'path', 'arguments', 'code', 'audit'},
    'tool_result': {'tool', 'status', 'category', 'text', 'path', 'audit'},
    'command_start': {'number', 'execution_limit', 'code', 'path', 'audit'},
    'command_result': {'number', 'execution_limit', 'exit_code', 'output', 'output_bytes', 'output_truncated', 'log', 'audit'},
    'command_error': {'number', 'execution_limit', 'category', 'outcome', 'log', 'audit'},
    'submission_rejected': {'category', 'status', 'path', 'audit'},
    'terminal': {'status', 'category', 'sealed_evidence', 'cleanup_complete', 'audit_complete',
                 'model_calls', 'executions', 'path', 'audit'},
}
VERBOSE_FIELDS = {'code', 'arguments', 'text', 'output'}
PATH_FIELDS = {'path', 'log', 'audit'}


def clip_utf8(text, limit):
    raw = text.encode('utf-8')
    if len(raw) <= limit:
        return text
    marker = '\n[truncated; see audit reference]'
    return raw[:limit - len(marker.encode())].decode('utf-8', errors='ignore') + marker


def escape_controls(text):
    pieces = []
    for char in text:
        code = ord(char)
        if char in '\n\t':
            pieces.append(char)
        elif unicodedata.category(char) in {'Cc', 'Cf', 'Cs', 'Zl', 'Zp'}:
            pieces.append(f'\\x{code:02x}' if code < 256 else f'\\u{code:04x}')
        else:
            pieces.append(char)
    return ''.join(pieces)


class ProgressReporter:
    """Callbacks are observational. Ordinary failures disable this shared sink."""
    def __init__(self, callback=None, secrets=()):
        self.callback = callback
        self.secrets = set()
        for value in secrets:
            self.add_secret(value)

    def add_secret(self, value):
        if isinstance(value, str) and value:
            self.secrets.add(value)

    def emit(self, kind, payload):
        if self.callback is None or kind not in FIELDS:
            return
        try:
            clean = {}
            for key in FIELDS[kind]:
                value = payload.get(key)
                if value is None:
                    continue
                if isinstance(value, str):
                    # Mask before truncation, including secrets crossing a cap.
                    for secret in sorted(self.secrets, key=len, reverse=True):
                        value = value.replace(secret, '[REDACTED]')
                    value = escape_controls(value)
                    limit = PATH_LIMIT if key in PATH_FIELDS else CODE_LIMIT if key == 'code' else TEXT_LIMIT
                    clean[key] = clip_utf8(value, limit)
                elif type(value) in {bool, int, float}:
                    clean[key] = value
            self.callback(kind, clean)
        except Exception:
            self.callback = None
        # KeyboardInterrupt/SystemExit are intentionally not swallowed.


class ResearchDisplay:
    def __init__(self, level='basic', write=None):
        if level not in {'basic', 'verbose', 'off'}:
            raise ValueError('research display must be basic, verbose, or off')
        self.level = level
        self.write = write or (lambda value: print(value, flush=True))
        self.warned = False

    def __call__(self, kind, payload):
        if self.level == 'off':
            return
        if self.level == 'verbose' and not self.warned:
            self.warned = True
            self.write('[research] 详细显示警告：Verbose previews can contain sensitive input, code and output. '
                       'Parent tool returns remain fully visible in every display mode.')
        if kind == 'model_response' and self.level != 'verbose':
            return
        metadata = {key: value for key, value in payload.items() if key not in VERBOSE_FIELDS}
        # Audit reference first, so even an event-size truncation preserves it.
        ordered = {'audit': metadata.pop('audit')} if 'audit' in metadata else {}
        ordered.update(metadata)
        number = f"{payload.get('number', '?')}/{payload.get('execution_limit', '?')}"
        model_error = payload.get('transport_error') or (
            f"HTTP {payload['http_status']}" if payload.get('http_status') else payload.get('category', 'ModelError'))
        labels = {
            'stage': {'staging_inputs': '准备研究输入', 'starting_runtime': '启动隔离运行环境',
                      'runtime_ready': '运行环境就绪', 'validating_submission': '校验并封存提交'}.get(payload.get('stage'), '研究阶段'),
            'model_request': f"研究模型调用 {payload.get('call', '?')}/{payload.get('model_calls_limit', '?')}；剩余调用 {payload.get('calls_remaining', '?')}，剩余命令 {payload.get('executions_remaining', '?')}",
            'model_response': '研究模型公开回复',
            'model_retry': f"模型请求失败（{model_error}）；{payload.get('delay_seconds', '?')} 秒后重试 "
                           f"{payload.get('retry', '?')}/{payload.get('retry_limit', '?')}，保留已有工作",
            'model_error': f"模型请求失败（{model_error}）；停止重试：" + {
                'runtime_stopped': '沙箱已停止', 'non_retryable': '该错误不可自动重试',
                'call_limit': '模型调用额度耗尽', 'retry_exhausted': '重试次数耗尽',
                'insufficient_time': '剩余研究时间不足',
            }.get(payload.get('status'), '请求未恢复'),
            'tool_request': '收到工具请求（尚未执行）',
            'tool_result': '工具返回：' + ('完成' if payload.get('status') == 'ok' else '出错'),
            'command_start': f'命令 {number} 已接受，开始执行',
            'command_result': f"命令 {number} " + ('成功结束' if payload.get('exit_code') == 0 else '失败退出' if type(payload.get('exit_code')) is int else '结果未知') + f"（退出码 {payload.get('exit_code', '?')}）",
            'command_error': f'命令 {number} ' + {'cancelled': '已取消，结果未知', 'timeout': '超时，结果未知',
                             'deadline': '达到研究时限，结果未知', 'archive_failed': '输出归档失败，未确认完成',
                             'resource_limit': '资源限制触发，结果未知'}.get(payload.get('outcome'), '执行结果未知'),
            'submission_rejected': '提交校验未通过，可修复后重试',
            'terminal': '研究结束：' + {
                'success': '已返回封存证据', 'failed': '未完成，未返回封存证据',
                'call_limit': '模型调用额度耗尽，未返回封存证据',
                'deadline': '达到研究时限，未返回封存证据',
                'timeout': '超时，结果未知，未返回封存证据',
                'unknown': '执行结果未知，未返回封存证据',
                'archive_failed': '输出归档失败，未返回封存证据',
                'resource_limit': '资源限制触发，未返回封存证据',
                'cancelled': '已取消，未返回封存证据',
                'cleanup_failed': '清理失败，未返回封存证据',
                'audit_failed': '审计失败，未返回封存证据',
            }.get(payload.get('status'), '未完成，未返回封存证据'),
        }
        block = '[research] ' + labels.get(kind, '研究进度')
        block += '\n  ' + json.dumps(ordered, ensure_ascii=False, sort_keys=False)
        if self.level == 'verbose':
            for key in ('arguments', 'code', 'text', 'output'):
                if key in payload:
                    label = 'combined stdout/stderr' if key == 'output' else key
                    block += '\n  ' + label + ':\n' + '\n'.join('    ' + line for line in payload[key].split('\n'))
        self.write(clip_utf8(block, EVENT_LIMIT))
