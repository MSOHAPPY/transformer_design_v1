"""CLI entry point: evaluate structured JSON input or run S13-1000 benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assembly import create_oil_distribution_evaluator, build_s13_1000_benchmark
from .domain import (
    TransformerSpec,
    DesignVariables,
    ProcessConfig,
    FidelityMode,
    ImpedanceModelType,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Oil-immersed transformer electromagnetic evaluator")
    parser.add_argument("--input", type=str, default=None, help="Path to JSON input {spec, variables, config}")
    parser.add_argument("--output", type=str, default=None, help="Path to write JSON EvaluationResult")
    parser.add_argument(
        "--fidelity",
        type=str,
        choices=[m.value for m in FidelityMode],
        default=FidelityMode.ACCURATE.value,
    )
    parser.add_argument(
        "--impedance",
        type=str,
        choices=[m.value for m in ImpedanceModelType],
        default=ImpedanceModelType.LEGACY_V83.value,
    )
    args = parser.parse_args()

    evaluator = create_oil_distribution_evaluator()

    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        spec = TransformerSpec.from_dict(payload["spec"])
        variables = DesignVariables.from_dict(payload["variables"])
        config = ProcessConfig.from_dict(payload["config"])
    else:
        spec, variables, config = build_s13_1000_benchmark(
            fidelity=FidelityMode(args.fidelity),
            impedance_model=ImpedanceModelType(args.impedance),
        )

    result = evaluator.evaluate(spec, variables, config)
    out_json = result.to_json(indent=2)
    if args.output:
        Path(args.output).write_text(out_json, encoding="utf-8")
    else:
        print(out_json)


if __name__ == "__main__":
    main()
