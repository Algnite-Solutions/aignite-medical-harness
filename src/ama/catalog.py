"""Dataset contract shared by import, preparation and regression.

Source splits describe the upstream data. Suites describe a reviewed evaluation
cohort; importing a train/test/smoke split never implicitly selects a suite.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Benchmark:
    scorer: str
    importer: str
    vision: bool = False
    tools: bool = False
    sample_version: str | None = None
    full_version: str | None = None
    sample_count: int | None = None
    full_count: int | None = None
    tool_names: tuple[str, ...] = ()
    tool_files: tuple[str, ...] = ()
    tool_module: str | None = None
    sample_exception: str | None = None
    unavailable: str | None = None


# Registration does not enable execution. Counts and exceptions are reviewed
# here, rather than inferred from directory names or a CLI limit.
REGISTRY = {
    'pmc-vqa': Benchmark('pmc_vqa_choice_v1', 'pmc_vqa', vision=True,
        unavailable='sample/full: fixed study cohort only; regression bundles not prepared'),
    'vqa-rad': Benchmark('vqa_rad_automedbench_v1', 'vqa_rad', vision=True,
        unavailable='sample/full: standalone datasets exist; regression bundles not prepared'),
    'agentclinic-medqa': Benchmark('agentclinic_medqa_exact_v1', 'agentclinic', tools=True,
        sample_version='source-order-dev5-eval10-v1', sample_count=10,
        tool_names=('ask_patient', 'request_test'), tool_files=('agentclinic_roles.jsonl',),
        tool_module='ama.importers.agentclinic_tools',
        sample_exception='First-run mechanism pilot: ten evaluation cases after five development cases',
        unavailable='full: not prepared'),
    **{f'agentclinic-{name}': Benchmark('agentclinic_exact_v1', 'agentclinic_variants',
       vision=name == 'nejm', tools=True, sample_version=version, sample_count=count,
       tool_names=('ask_patient', 'request_test', 'request_image') if name == 'nejm' else ('ask_patient', 'request_test'),
       tool_files=('agentclinic_roles.jsonl', 'agentclinic_images.json') if name == 'nejm' else ('agentclinic_roles.jsonl',),
       tool_module='ama.importers.agentclinic_tools', sample_exception=reason,
       unavailable='full: not prepared') for name, version, count, reason in (
           ('spec', 'source-order-10-v1', 10, 'Ten cases in source order for the first mechanism sample'),
           ('mimiciv', 'source-order-10-v1', 10, 'Ten cases in a credentialed local sample'),
           ('lang', 'paired-first2-7-languages-v1', 14, 'Two complete seven-language pairs'),
           ('nejm', 'source-order-on-request-10-v1', 10, 'Ten cases in the on-request image protocol'),
       )},
    'medframeqa': Benchmark('medframeqa_v1', 'medframeqa', vision=True, unavailable='sample/full: shared standard suites not prepared'),
    'medxpertqa-mm': Benchmark('medxpertqa_mm_v1', 'medxpertqa_mm', vision=True,
        sample_version='mm-test-sha256-seed42-v1', full_version='mm-test-sha256-seed42-v1',
        sample_count=100, full_count=2000),
    'mimic-cdm': Benchmark('mimic_cdm_open', 'mimic_cdm', tools=True,
        sample_version='open100-interactive-v1', sample_count=100,
        tool_names=('physical_examination', 'laboratory_results', 'microbiology', 'list_imaging', 'imaging'),
        tool_files=('cases.jsonl', 'lab_mapping.json'), tool_module='ama.importers.mimic_cdm_tools',
        unavailable='full: not prepared; reconstructed sample is not historical verification'),
    'mimic-cxr': Benchmark('mimic_cxr_automedbench_v1', 'mimic_cxr_cli', vision=True,
        sample_version='findings100-v1', full_version='findings-test-v1', sample_count=100, full_count=2138),
    'pathvqa': Benchmark('pathvqa_v1', 'pathvqa', vision=True,
        sample_version='pr100', full_version='test-7568940', sample_count=100, full_count=6719),
    'slake': Benchmark('slake_v1', 'slake', vision=True,
        sample_version='pr100', sample_count=100,
        unavailable='full: not prepared'),
    'rocov2': Benchmark('rocov2', 'rocov2_cli', vision=True, unavailable='sample/full: unprepared'),
    'symptom2disease': Benchmark('symptom2disease_v1', 'symptom2disease', unavailable='sample/full: unprepared'),
    'medagentbench': Benchmark('medagentbench', 'medagentbench', tools=True,
        sample_version='original-smoke30-v1', full_version='test300-v1', sample_count=30, full_count=300,
        tool_names=('patient_search', 'patient_information', 'laboratory_results', 'submit_order', 'record_observation'),
        tool_files=('patients.jsonl', 'cases.jsonl'), tool_module='ama.importers.medagentbench',
        sample_exception='Original upstream smoke: ten task classes, three tasks each; preserves SMOKE_IDS'),
}

CDM_RECONSTRUCTED_VERSION = 'reconstructed-open100-interactive-seed42-v1'
SAMPLE_LOCKS = {
    'mimic-cxr': '8c227c1882879d1c88dfb3ec7d2f4b0b83e8665f296d6f3552c9fde7029e98a6',
    'pathvqa': '1ce6ecf9e5ae43bb51d5661201b19dd82754a0bf6a624afac3cfc01dd974699c',
}


def suite_directory(nas_root, benchmark, suite):
    from pathlib import Path
    if benchmark not in REGISTRY or suite not in {'sample', 'full'}:
        raise ValueError('unregistered benchmark or suite')
    return Path(nas_root) / 'processed' / 'ama-evaluation' / benchmark / suite
