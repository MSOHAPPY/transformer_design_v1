"""Zero-I/O hot-path engineering data repository loaded from CSV/JSON."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class CoreStepRecord:
    diameter_mm: float
    gross_area_cm2: float
    corner_weight_ref: float
    widths_mm: Tuple[float, ...]
    half_thicknesses_mm: Tuple[float, ...]
    total_stack_mm: float


class EngineeringDatabase:
    """In-memory read-only engineering lookup tables loaded once at startup."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.round_wires: Tuple[Tuple[float, float], ...] = self._load_round_wires()
        self.flat_thicknesses_mm: Tuple[float, ...] = self._load_single_col_csv(
            self.data_dir / "tables" / "wires_flat_thickness.csv", "thickness_mm"
        )
        self.flat_widths_mm: Tuple[float, ...] = self._load_single_col_csv(
            self.data_dir / "tables" / "wires_flat_width.csv", "width_mm"
        )
        self.graded_insulation_legacy: Tuple[Tuple[int, ...], ...] = self._load_graded_table(
            self.data_dir / "tables" / "graded_insulation_legacy.csv"
        )
        self.graded_insulation_clean: Tuple[Tuple[int, ...], ...] = self._load_graded_table(
            self.data_dir / "tables" / "graded_insulation_clean.csv"
        )
        self.core_tables: Dict[str, Dict[int, CoreStepRecord]] = {
            "TXB52005": self._load_core_table(
                self.data_dir / "tables" / "core_steps_circular_txb52005.csv"
            ),
            "TX52005": self._load_core_table(
                self.data_dir / "tables" / "core_steps_oblong_tx52005.csv"
            ),
        }
        self.conductors: Dict[str, Dict[str, float]] = self._load_json(
            self.data_dir / "materials" / "conductors.json"
        )
        self.silicon_steel: Dict[str, Any] = self._load_json(
            self.data_dir / "materials" / "silicon_steel.json"
        )
        self.gb_standards: Dict[str, Dict[str, Any]] = self._load_json(
            self.data_dir / "standards" / "gb_series.json"
        )

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _load_round_wires(self) -> Tuple[Tuple[float, float], ...]:
        path = self.data_dir / "tables" / "wires_round.csv"
        rows: List[Tuple[float, float]] = []
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append((float(r["bare_diameter_mm"]), float(r["insulated_diameter_mm"])))
        return tuple(rows)

    @staticmethod
    def _load_single_col_csv(path: Path, col: str) -> Tuple[float, ...]:
        vals: List[float] = []
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vals.append(float(r[col]))
        return tuple(vals)

    @staticmethod
    def _load_graded_table(path: Path) -> Tuple[Tuple[int, ...], ...]:
        table: List[Tuple[int, ...]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for r in reader:
                table.append(tuple(int(x) for x in r[1:]))
        return tuple(table)

    @staticmethod
    def _load_core_table(path: Path) -> Dict[int, CoreStepRecord]:
        records: Dict[int, CoreStepRecord] = {}
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                d = int(round(float(r["DOOO"])))
                widths: List[float] = []
                thicks: List[float] = []
                for k in range(1, 11):
                    w_val = float(r[f"A{k}"])
                    b_val = float(r[f"B{k}"])
                    if w_val <= 0.0:
                        break
                    widths.append(w_val)
                    thicks.append(b_val)
                records[d] = CoreStepRecord(
                    diameter_mm=float(r["DOOO"]),
                    gross_area_cm2=float(r["S100"]),
                    corner_weight_ref=float(r["GJ100"]),
                    widths_mm=tuple(widths),
                    half_thicknesses_mm=tuple(thicks),
                    total_stack_mm=float(r["T"]),
                )
        return records

    def get_core_table(self, table_name: str) -> Dict[int, CoreStepRecord]:
        if table_name not in self.core_tables:
            archive_path = self.data_dir / "mdb_archive" / f"{table_name}.csv"
            if not archive_path.exists():
                raise KeyError(f"Unknown core step table: {table_name}")
            self.core_tables[table_name] = self._load_core_table(archive_path)
        return self.core_tables[table_name]

    def get_gb_standard(self, series: str, capacity_kva: int) -> Dict[str, Any]:
        if series not in self.gb_standards:
            raise KeyError(f"Unknown GB series: {series}")
        key = str(int(capacity_kva))
        if key not in self.gb_standards[series]:
            raise KeyError(f"Capacity {capacity_kva} kVA not found in series {series}")
        return self.gb_standards[series][key]
