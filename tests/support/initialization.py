"""Shared synthetic helpers extracted without changing their behavior."""
import json
from pathlib import Path
import pytest
from ama.remote_tools.cli import main
from ama.remote_tools.data import InitConfig, RegisteredData, initialize
from ama.remote_tools.protocol import RemoteError
from ama.regression.inputs import digest, read_json
from ama.regression.prepare import prepare_bundle
from tests.support.regression import cdm_source

def prepared(tmp_path,extra_case=False):
    source,cohort=cdm_source(tmp_path)
    p=source/'cases.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
    for row in rows:
        row.update(pe='synthetic PE',microbiology=[],imaging=[])
        if extra_case:row['targets']={'diagnosis':'MUST NOT ENTER DATABASE'}
    p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    bundle=tmp_path/'bundle'
    prepare_bundle(source=source,out=bundle,benchmark='mimic-cdm',suite='sample',source_lock=cohort,
                   trusted_source_sha256=digest(cohort))
    config=InitConfig.model_validate({'schema':'ama-tools-init-v1','input_directory':str(bundle/'inputs'),
        'input_lock_sha256':digest(bundle/'inputs/input-lock.json'),'source_lock_sha256':digest(cohort),
        'tool_source':str(source),'tool_lock_sha256':digest(bundle/'tools/tool-data.json'),
        'data_version':'synthetic-open100-tools-v1','output_directory':str(tmp_path/'tool-data')})
    return source,bundle,config
