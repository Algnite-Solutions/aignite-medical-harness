import importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'scripts/compare_vlm_confidence_models.py'
s=importlib.util.spec_from_file_location('model_comparison',p);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)

def test_identical_models_have_zero_paired_correlation_difference():
 xy=[(.1,0),(.2,.125),(.5,.5),(.8,.75),(1,1)]
 out=M.paired_interval(xy,xy,draws=500)
 for key in ['pearson_delta','spearman_delta']:
  assert out[key]['low']==out[key]['high']==0

def test_vectorized_correlations_match_scalar_and_mark_constant_axes():
 x=np.array([[1.,2.,3.],[3.,2.,1.],[1.,1.,1.]])
 y=np.array([[0.,1.,2.],[0.,1.,2.],[0.,1.,2.]])
 r=M.rows_corr(x,y)
 assert np.allclose(r[:2],[M.corr(x[i],y[i])for i in range(2)])
 assert np.isnan(r[2])

def test_missing_metric_still_produces_a_report_without_inventing_zero_scores():
 import tempfile,json
 with tempfile.TemporaryDirectory() as d:
  root=Path(d);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
  rows=[{'case_id':f'case-{i:06d}','rows':[{'sample':j,'correct':0,'scores':{}}for j in range(8)]}for i in range(720)]
  summary={'methods':[{'method':'token_min'}],'labeled_answers':5760,'accuracy_on_labeled':0.0}
  for target in [old,new]:
   (target/'results.json').write_text(json.dumps(rows));(target/'summary.json').write_text(json.dumps(summary))
  plot_module=Path(__file__).resolve().parents[1]/'scripts/analyze_vlm_confidence_correlations.py'
  result=M.run(old,new,root/'comparison',plot_module)
  assert result.exists()
  table=json.loads((root/'comparison/correlations_comparison.json').read_text())
  assert table[0]['matched_cases']['available']['n_cases']==0
  assert table[0]['matched_cases']['available']['qwen38']['pearson_r']is None
