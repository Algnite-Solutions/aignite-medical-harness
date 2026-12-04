"""Importers: offline conversions into AMA Dataset. The runner never knows
where data came from. Each importer emits a dataset directory + adapter report."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple


class ImportCommand(NamedTuple):
    name: str
    configure: Callable[[ArgumentParser], None]
    run: Callable[[Namespace], dict[str, Any]]


def register_importers(subparsers: Any) -> None:
    """Register each importer's arguments and handler in one explicit catalog."""
    from . import (agentclinic, agentclinic_variants, medagentbench, medframeqa, medxpertqa_mm, mimic_cdm, mimic_cxr_cli, pathvqa,
                   rocov2_cli, slake, symptom2disease, vqa_rad)
    from ..catalog import REGISTRY
    from . import pmc_vqa

    commands = (
        ImportCommand("pmc-vqa", pmc_vqa.configure_cli, pmc_vqa.import_from_cli),
        ImportCommand("vqa-rad", vqa_rad.configure_cli, vqa_rad.import_from_cli),
        ImportCommand("agentclinic-medqa", agentclinic.configure_cli, agentclinic.import_from_cli),
        ImportCommand("medframeqa", medframeqa.configure_cli, medframeqa.import_from_cli),
        ImportCommand("medxpertqa-mm", medxpertqa_mm.configure_cli, medxpertqa_mm.import_from_cli),
        ImportCommand("mimic-cxr", mimic_cxr_cli.configure_cli,
                      mimic_cxr_cli.import_from_cli),
        ImportCommand("pathvqa", pathvqa.configure_cli, pathvqa.import_from_cli),
        ImportCommand("slake", slake.configure_cli, slake.import_from_cli),
        ImportCommand("rocov2", rocov2_cli.configure_cli, rocov2_cli.import_from_cli),
        ImportCommand("symptom2disease", symptom2disease.configure_cli,
                      symptom2disease.import_from_cli),
    )
    commands += (
        ImportCommand('mimic-cdm', mimic_cdm.configure_cli, mimic_cdm.import_from_cli),
        ImportCommand('medagentbench', medagentbench.configure_cli, medagentbench.import_from_cli),
    )
    commands += tuple(ImportCommand(name, agentclinic_variants.configure_cli, agentclinic_variants.import_from_cli)
                      for name in agentclinic_variants.SOURCE_FILES)
    if {command.name for command in commands} != set(REGISTRY):
        raise ValueError('Every importer must declare a catalog benchmark and both suite statuses')
    for command in commands:
        parser = subparsers.add_parser(command.name)
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        command.configure(parser)
        parser.set_defaults(import_handler=validated_import(command))



def validated_import(command):
    """Every unified importer validates AMA output through the same boundary."""
    def run(args):
        from ..data import validate_dataset
        report = command.run(args)
        outputs = report.get('outputs', [args.out])
        if not outputs or any(validate_dataset(Path(output)) for output in outputs):
            raise ValueError('invalid imported AMA dataset')
        return report
    return run
