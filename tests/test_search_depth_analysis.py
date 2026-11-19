import importlib
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'search-depth'))
    return importlib.import_module('analyze_depth_study')


def test_rank_ties_are_averaged(analysis):
    assert analysis.ranks([3,1,1,2]).tolist()==[3,.5,.5,2]


def test_gain_baseline_coupling_is_not_evidence_of_depth_benefit(analysis):
    baseline=np.array([0,.1,.2,.3,.4])
    depth1=np.full(5,.5);depth3=np.full(5,.5)
    assert analysis.spearman(baseline,depth3-baseline)==pytest.approx(-1)
    assert analysis.spearman(baseline,depth3-depth1) is None


def test_holm_adjusts_primary_family_monotonically(analysis):
    assert analysis.holm([.01,.03,.04])==pytest.approx([.03,.06,.06])


def synthetic():
    cases=['case1','case2','case3','case4'];metrics=['answer_concentration','evidence_sufficiency','oracle_similarity']
    jobs=[];rows=[];baseline=[]
    for index,case in enumerate(cases):
        b=index/10
        for group in ('full_tools','without_pubmed'):
            baseline.extend({'group':group,'case_id':case,'repeat':i,'f1':b,'failure':None} for i in range(1,9))
        for metric in metrics:
            for d in (1,2,3):
                job={'metric':metric,'depth':d,'case_id':case,'repeat':1};jobs.append(job)
                rows.append({**job,'f1':.2+b+(d-1)*.05*(1-b),'stop':'final_answer','model_requests':d*100,'usage':{'total_tokens':d*1000}})
    return {'case_ids':cases,'metrics':metrics,'depths':[1,2,3],'repeats':1,'jobs':jobs},rows,baseline


def test_primary_analysis_detects_extra_depth_benefit_for_lower_baseline(analysis):
    plan,rows,baseline=synthetic()
    report,per_case=analysis.analyze(plan,rows,baseline,bootstrap=100,corr_bootstrap=100,permutations=200)
    assert len(report['groups'])==9 and len(per_case)==4
    assert report['search_runs']==36 and report['search_repeats']==1
    assert all(item['association']['spearman_rho']==pytest.approx(-1) for item in report['primary_difficulty_depth_associations'])
    assert report['complete_case_sensitivity']['n_cases']==4


def test_final_analysis_rejects_missing_results(analysis):
    plan,rows,baseline=synthetic()
    with pytest.raises(ValueError,match='every planned result'):
        analysis.analyze(plan,rows[:-1],baseline,bootstrap=10,corr_bootstrap=10,permutations=10)


def test_standalone_plot_artifacts_are_created(analysis,tmp_path,monkeypatch):
    study=Path(__file__).resolve().parents[1]/'runs/experiments/medthink50_search_depth123_20261025_180257'
    if not (study/'analysis_dependencies/matplotlib').exists():pytest.skip('Isolated plotting dependency not installed')
    monkeypatch.setenv('MPLCONFIGDIR',str(tmp_path/'matplotlib-config'))
    plan,rows,baseline=synthetic()
    report,per_case=analysis.analyze(plan,rows,baseline,bootstrap=50,corr_bootstrap=20,permutations=50)
    analysis.plots(report,per_case,tmp_path,study)
    assert all((tmp_path/(name+ext)).stat().st_size>1000 for name in
        ('depth_performance','difficulty_depth_benefit','per_case_gains') for ext in ('.png','.pdf'))
