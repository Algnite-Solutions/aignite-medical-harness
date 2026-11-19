// Run with node --test tests/search_trajectory_ui.test.cjs. No models or network.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../src/ama/web_static/medagentbench-search.js'), 'utf8');
// Execute the actual pure grouping functions, without booting the browser app.
const context = vm.createContext({});
vm.runInContext(source.slice(source.indexOf('  function candidateEvents('), source.indexOf('  function actionName(')), context);
const group = (events, row, horizon) => JSON.parse(JSON.stringify(context.trajectorySteps(events, row, horizon)));
const row = {label: 'checkpoint-001/root-000/path-000'};
const event = (label, kind = 'model_response', fields = {}) => ({label, kind, ...fields});
const root = 'checkpoint-001/root-000';

test('depth 2 inherits the common first step and includes second-step tool results', () => {
  const events = [event(root+'/step-001', 'branch_step', {terminal: false}),
    event(root+'/step-001/tool-first', 'model_response', {role: 'vision'}),
    event(row.label+'/step-002', 'tool_call', {tool_call_id: 'second'}),
    event(row.label+'/step-002', 'tool_result', {tool_call_id: 'second', content_preview: 'second result'}),
    event(row.label+'/step-002', 'branch_step', {terminal: false})];
  const steps = group(events, row, 2);
  assert.deepEqual(steps.map(s => s.number), [1, 2]);
  assert.equal(steps[0].events.length, 2);
  assert.equal(steps[1].events.find(e => e.kind === 'tool_result').content_preview, 'second result');
});

test('does not mix other paths, roots, checkpoints, or prefix collisions', () => {
  const labels = [root+'/step-001', row.label+'/step-002',
    root+'/path-001/step-002', root+'/path-0000/step-002',
    root+'0/step-001', 'checkpoint-002/root-000/step-001'];
  const steps = group(labels.map(label => event(label)), row, 2);
  assert.deepEqual(steps.flatMap(s => s.events.map(e => e.label)), labels.slice(0, 2));
});

test('terminal second-step answer remains visible without tool calls', () => {
  const steps = group([event(root+'/step-001', 'branch_step', {terminal: false}),
    event(row.label+'/step-002', 'model_response', {role: 'agent', content_preview: 'Final diagnosis: Beta'}),
    event(row.label+'/step-002', 'branch_step', {terminal: true, prediction: 'Beta'})], row, 2);
  assert.equal(steps.length, 2);
  assert.equal(steps[1].done.prediction, 'Beta');
  assert.equal(steps[1].events[0].content_preview, 'Final diagnosis: Beta');
});

test('early terminal shrinks a depth 3 path rather than inventing extra steps', () => {
  const steps = group([event(root+'/step-001', 'branch_step', {terminal: true, prediction: 'Beta'})], row, 3);
  assert.equal(steps.length, 1);
});

test('pending second step is represented while probes are excluded', () => {
  const steps = group([event(root+'/step-001', 'branch_step', {terminal: false}),
    event(row.label+'/evaluate/sample-001', 'model_response', {role: 'metric_probe'}),
    event(row.label+'/step-002', 'model_request', {role: 'metric_probe'})], row, 2);
  assert.equal(steps.length, 2);
  assert.deepEqual(steps[1].events, []);
  assert.equal(steps[1].done, null);
});

test('depth 3 and plain Agent group all model and vision events by action step', () => {
  const labels = [root+'/step-001', row.label+'/step-002/tool-read', row.label+'/step-003'];
  assert.deepEqual(group(labels.map(label => event(label)), row, 3).map(s => s.events[0].label), labels);
  const plain = group([event('plain/step-001'), event('plain/step-002/tool-read'), event('initial/sample-001')], {label: 'plain'}, 1);
  assert.deepEqual(plain.map(s => s.number), [1, 2]);
  assert.equal(plain[1].events[0].label, 'plain/step-002/tool-read');
});
