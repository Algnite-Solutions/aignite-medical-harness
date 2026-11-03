"""AMA --tools adapter; trusted episode binding contains no clinical labels."""
import json
import os
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from ama.tools import Tool, ToolResult
from ama.medgemma_mri.schema import ReadRequest, Observation

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def make_tools(dataset_dir, episode_id):
    if dataset_dir is None or episode_id is None:
        raise ValueError('MRI requires episode binding')
    # Separate operator-approved mapping, never targets or future turns.
    binding = json.loads(Path(os.environ['MRI_EPISODE_BINDINGS']).read_text())
    row = binding[str(Path(dataset_dir).resolve())][episode_id]
    case = row['case_id']
    sequences = row['sequences']
    def read_mri(sequence, question, slices=16):
        if sequence not in sequences:
            raise ValueError('sequence not bound to episode')
        query = ReadRequest(case_id=case, sequence=sequence, question=question, slices=slices)
        # Loopback-only transport; remote DGX is reached via SSH tunnel.
        port = int(os.environ.get('MRI_PORT', '8771'))
        if not 1 <= port <= 65535:
            raise ValueError('invalid port')
        key = Path(os.environ['MRI_KEY_FILE']).read_text().strip()
        req = Request(f'http://127.0.0.1:{port}/read', data=query.model_dump_json().encode(),
                      headers={'Content-Type':'application/json', 'X-API-Key':key})
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=150) as response:
                raw = response.read(65537)
                if len(raw)>65536:
                    raise ValueError('oversized_response')
            result = Observation.model_validate_json(raw)
            if result.request != query:
                raise ValueError('response_binding_mismatch')
            return ToolResult(result.model_dump_json(), evidence_ids=[result.evidence_id])
        except Exception:
            return ToolResult(json.dumps({'error':'mri_call_failed', 'execution_success':False}))
    schema = ReadRequest.model_json_schema()
    del schema['properties']['case_id']
    schema['required'].remove('case_id')
    schema['properties']['sequence']['enum'] = sequences
    return [Tool('read_mri', 'Observe current MRI sampled slices using MedGemma. Model observations are not verified diagnoses. Cite returned evidence ID.', schema, read_mri)]
