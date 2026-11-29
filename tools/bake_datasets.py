#!/usr/bin/env python3
"""Rebake the eggplant nutrients and lycopene spectrum used by the film.

Only the Python standard library is required. USDA data are fetched live;
the lycopene profile is a deterministic reconstruction from published
constraints, not a fabricated measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
EGGPLANT_PATH = ROOT / "src/data/eggplant-nutrients.json"
LYCOPENE_PATH = ROOT / "src/data/lycopene-spectrum.json"
DEFAULT_ACCESS_DATE = "2026-11-24"
FDC_ID = 169228
USDA_URL = "https://api.nal.usda.gov/fdc/v1/food/169228?api_key=DEMO_KEY"

# USDA nutrient IDs. Energy is intentionally selected as information, not mass.
SELECTED_NUTRIENT_IDS = (
    1008, 1051, 1003, 1004, 1007, 1005, 1079, 2000,
    1087, 1089, 1090, 1091, 1092, 1093, 1095, 1101,
    1162, 1165, 1166, 1167, 1175, 1177, 1180, 1106, 1185, 1123,
)
PROXIMATE_IDS = (1051, 1003, 1004, 1007, 1005)
FLOW_LABELS = {
    1051: "Water",
    1003: "Protein",
    1004: "Total lipid (fat)",
    1007: "Ash",
    1005: "Carbohydrate, by difference",
}
NUTRIENT_ROLES = {
    1008: "energy; not a mass component",
    1051: "mutually exclusive proximate mass component",
    1003: "mutually exclusive proximate mass component",
    1004: "mutually exclusive proximate mass component",
    1007: "mutually exclusive proximate mass component",
    1005: "mutually exclusive proximate mass component; includes fiber and sugars",
    1079: "informational subset of carbohydrate; not an additional Sankey flow",
    2000: "informational subset of carbohydrate; not an additional Sankey flow",
}


def decimal_value(value: Any) -> Decimal:
    if value is None:
        raise ValueError("USDA returned a selected nutrient without an amount")
    return Decimal(str(value))


def fetch_usda(api_key: str) -> tuple[dict[str, Any], bytes]:
    query = urllib.parse.urlencode({"api_key": api_key})
    url = f"https://api.nal.usda.gov/fdc/v1/food/{FDC_ID}?{query}"
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "HungerG-dataset-baker/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    record = json.loads(payload.decode("utf-8"))
    if record.get("fdcId") != FDC_ID or record.get("description") != "Eggplant, raw":
        raise ValueError("USDA response is not the expected raw eggplant record")
    return record, payload


def build_eggplant(access_date: str, usda_json: Path | None = None) -> dict[str, Any]:
    if usda_json is None:
        api_key = os.environ.get("USDA_API_KEY") or os.environ.get("FDC_API_KEY") or "DEMO_KEY"
        record, payload = fetch_usda(api_key)
    else:
        payload = usda_json.read_bytes()
        record = json.loads(payload.decode("utf-8"))
        if record.get("fdcId") != FDC_ID or record.get("description") != "Eggplant, raw":
            raise ValueError("Cached JSON is not the expected raw eggplant API response")
    entries = {
        item["nutrient"]["id"]: item
        for item in record["foodNutrients"]
        if "amount" in item and item.get("nutrient", {}).get("id") in SELECTED_NUTRIENT_IDS
    }
    missing = sorted(set(SELECTED_NUTRIENT_IDS) - set(entries))
    if missing:
        raise ValueError(f"USDA response is missing selected nutrient IDs: {missing}")

    nutrients: list[dict[str, Any]] = []
    for nutrient_id in SELECTED_NUTRIENT_IDS:
        item = entries[nutrient_id]
        nutrient = item["nutrient"]
        derivation = item.get("foodNutrientDerivation") or {}
        food_source = derivation.get("foodNutrientSource") or {}
        detail: dict[str, Any] = {
            "nutrientId": nutrient_id,
            "nutrientNumber": nutrient.get("number"),
            "foodNutrientId": item.get("id"),
            "name": nutrient["name"],
            "amount": float(decimal_value(item["amount"])),
            "unit": nutrient["unitName"],
            "basis": "per_100_g",
            "role": NUTRIENT_ROLES.get(nutrient_id, "informational; already contained in proximate mass"),
            "derivationCode": derivation.get("code"),
            "sourceCode": food_source.get("code"),
        }
        for key in ("dataPoints", "min", "max"):
            if item.get(key) is not None:
                detail[key] = item[key]
        nutrients.append(detail)

    flows: list[dict[str, Any]] = []
    flow_sum = Decimal("0")
    for nutrient_id in PROXIMATE_IDS:
        value = decimal_value(entries[nutrient_id]["amount"])
        if entries[nutrient_id]["nutrient"]["unitName"] != "g":
            raise ValueError(f"Proximate nutrient {nutrient_id} is not reported in grams")
        flow_sum += value
        flows.append({
            "id": f"nutrient-{nutrient_id}",
            "label": FLOW_LABELS[nutrient_id],
            "value": float(value),
            "unit": "g",
            "nutrientId": nutrient_id,
            "kind": "mass_component",
        })
    remainder = Decimal("100") - flow_sum
    if remainder < 0:
        raise ValueError("Rounded USDA proximates exceed 100 g; review the partition before baking")
    flows.append({
        "id": "remainder",
        "label": "Reconciliation remainder",
        "value": float(remainder),
        "unit": "g",
        "nutrientId": None,
        "kind": "remainder",
    })

    source_node = {"id": "eggplant-100g", "label": "Eggplant, raw — 100 g", "kind": "source"}
    target_nodes = [
        {"id": flow["id"], "label": flow["label"], "kind": flow["kind"]}
        for flow in flows
    ]
    links = [
        {"source": source_node["id"], "target": flow["id"], "value": flow["value"], "unit": "g"}
        for flow in flows
    ]
    publication_date = datetime.strptime(record["publicationDate"], "%m/%d/%Y").date().isoformat()

    return {
        "schemaVersion": 1,
        "fdcId": record["fdcId"],
        "food": {
            "fdcId": record["fdcId"],
            "ndbNumber": record.get("ndbNumber"),
            "description": record["description"],
            "scientificName": record.get("scientificName"),
            "dataType": record.get("dataType"),
            "foodClass": record.get("foodClass"),
            "publicationDate": publication_date,
            "basis": "per_100_g_edible_portion",
        },
        "source": {
            "name": "USDA FoodData Central",
            "apiUrl": USDA_URL,
            "webUrl": f"https://fdc.nal.usda.gov/food-details/{FDC_ID}/nutrients",
            "accessedOn": access_date,
            "authentication": "USDA_API_KEY or FDC_API_KEY environment variable; DEMO_KEY fallback",
            "responseSha256": hashlib.sha256(payload).hexdigest(),
        },
        "nutrients": nutrients,
        "sankey": {
            "sourceNode": source_node,
            "nodes": [source_node, *target_nodes],
            "flows": flows,
            "links": links,
            "sourceTotal": 100.0,
            "targetTotal": float(flow_sum + remainder),
            "unit": "g",
            "balanceExact": flow_sum + remainder == Decimal("100"),
            "method": (
                "Water + protein + total lipid + ash + carbohydrate by difference + "
                "100 g reconciliation remainder. These are the non-overlapping USDA "
                "proximate components. Fiber and sugars are subsets of carbohydrate; "
                "vitamins, minerals, and energy are not additional mass flows."
            ),
        },
    }


# Visible-band reconstruction constraints. The exact triplet is published for
# ethanol by Jeffrey (1997) and for measured oil spectra by Fernandez-Pan et al.
PEAKS_NM = (444.0, 472.0, 503.0)
SIGMAS_NM = (12.0, 9.0, 11.0)
FIRST_TO_SECOND_PEAK_RATIO = 0.66  # illustrative curve-shape parameter, not a measurement
THIRD_TO_SECOND_BASELINE_RATIO = 0.83  # Jeffrey n-hexane %III/II table value
E1_PERCENT_AT_472 = 3470.0  # Jeffrey n-hexane table value, used only as an illustrative scale


def solve_linear(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Small Gaussian-elimination solver with partial pivoting."""
    size = len(vector)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        if abs(divisor) < 1e-15:
            raise ValueError("Singular matrix while fitting lycopene reconstruction")
        for index in range(column, size + 1):
            augmented[column][index] /= divisor
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[row][size] for row in range(size)]


def gaussian_sum(wavelength: float, amplitudes: list[float], centers: list[float]) -> float:
    return sum(
        amplitude * math.exp(-0.5 * ((wavelength - center) / sigma) ** 2)
        for amplitude, center, sigma in zip(amplitudes, centers, SIGMAS_NM)
    )


def derivative_system(
    amplitudes: list[float], centers: list[float]
) -> tuple[list[float], list[list[float]]]:
    residuals: list[float] = []
    jacobian: list[list[float]] = []
    for peak in PEAKS_NM:
        residual = 0.0
        row: list[float] = []
        for amplitude, center, sigma in zip(amplitudes, centers, SIGMAS_NM):
            distance = peak - center
            gaussian = amplitude * math.exp(-0.5 * (distance / sigma) ** 2)
            residual -= gaussian * distance / sigma**2
            # Derivative of the residual with respect to the component center.
            row.append(gaussian * (1.0 / sigma**2 - distance**2 / sigma**4))
        residuals.append(residual)
        jacobian.append(row)
    return residuals, jacobian


def solve_centers(amplitudes: list[float], initial: list[float]) -> list[float]:
    """Move Gaussian centers until the requested wavelengths are stationary points."""
    centers = list(initial)
    for _ in range(60):
        residuals, jacobian = derivative_system(amplitudes, centers)
        error = max(abs(value) for value in residuals)
        if error < 1e-13:
            return centers
        step = solve_linear(jacobian, [-value for value in residuals])
        damping = 1.0
        for _ in range(30):
            candidate = [
                max(peak - 5.0, min(peak + 5.0, center + damping * delta))
                for peak, center, delta in zip(PEAKS_NM, centers, step)
            ]
            next_residuals, _ = derivative_system(amplitudes, candidate)
            if max(abs(value) for value in next_residuals) < error:
                centers = candidate
                break
            damping *= 0.5
        else:
            raise ValueError("Could not place reconstructed lycopene maxima")
    raise ValueError("Lycopene maximum-placement solver did not converge")


def rounded(value: float, digits: int = 9) -> float:
    result = round(value, digits)
    # Suppress numerical ripple in the negligible far-UV tail. This is far below
    # the precision of the published constraints and does not touch the peaks.
    return 0.0 if abs(result) < 1e-8 else result


def build_lycopene(access_date: str) -> dict[str, Any]:
    amplitudes = [FIRST_TO_SECOND_PEAK_RATIO, 1.0, 0.85]
    centers = list(PEAKS_NM)
    for _ in range(100):
        centers = solve_centers(amplitudes, centers)
        heights = [gaussian_sum(peak, amplitudes, centers) for peak in PEAKS_NM]
        valley = min(gaussian_sum(480.0 + index * 0.5, amplitudes, centers) for index in range(21))
        first_error = heights[0] / heights[1] - FIRST_TO_SECOND_PEAK_RATIO
        third_error = (heights[2] - valley) / (heights[1] - valley) - THIRD_TO_SECOND_BASELINE_RATIO
        if max(abs(first_error), abs(third_error)) < 1e-11:
            break
        amplitudes[0] *= FIRST_TO_SECOND_PEAK_RATIO / (heights[0] / heights[1])
        amplitudes[2] *= (valley + THIRD_TO_SECOND_BASELINE_RATIO * (heights[1] - valley)) / heights[2]
    else:
        raise ValueError("Lycopene peak-ratio solver did not converge")

    amplitudes[1] = 1.0
    centers = solve_centers(amplitudes, centers)
    raw_heights = [gaussian_sum(peak, amplitudes, centers) for peak in PEAKS_NM]
    normalization = raw_heights[1]
    valley_value, valley_nm = min(
        (gaussian_sum(480.0 + index * 0.5, amplitudes, centers), 480.0 + index * 0.5)
        for index in range(21)
    )
    wavelengths = [350.0 + index * 0.5 for index in range(601)]
    absorbance = [rounded(gaussian_sum(value, amplitudes, centers) / normalization) for value in wavelengths]
    local_maxima = [
        wavelengths[index]
        for index in range(1, len(wavelengths) - 1)
        if absorbance[index] > absorbance[index - 1] and absorbance[index] >= absorbance[index + 1]
    ]
    if local_maxima != list(PEAKS_NM):
        raise ValueError(f"Unexpected reconstructed local maxima: {local_maxima}")
    if max(absorbance) != 1.0 or wavelengths[absorbance.index(max(absorbance))] != 472.0:
        raise ValueError("472 nm is not the unique strongest reconstructed peak")

    peaks = []
    for wavelength in PEAKS_NM:
        value = absorbance[wavelengths.index(wavelength)]
        peaks.append({
            "wavelengthNm": wavelength,
            "absorbance": value,
            "relativeTo472": value,
            "e1PercentAbsorbance": rounded(value * E1_PERCENT_AT_472, 3),
        })

    return {
        "schemaVersion": 1,
        "compound": "lycopene",
        "measurementStatus": "reconstruction_not_measurement",
        "isMeasuredData": False,
        "visualUse": "Plot wavelength_nm against absorbance. Mandatory peaks: 444, 472, 503 nm; 472 nm is strongest.",
        "accessedOn": access_date,
        "wavelengthUnit": "nm",
        "absorbanceUnit": "dimensionless; normalized to 1.0 at 472 nm",
        "e1PercentUnit": "L g^-1 cm^-1; illustrative scale, not a measurement",
        "wavelength_nm": wavelengths,
        "absorbance": absorbance,
        "absorbance_e1_percent": [rounded(value * E1_PERCENT_AT_472, 3) for value in absorbance],
        "points": [
            {"wavelength": wavelength, "absorbance": value}
            for wavelength, value in zip(wavelengths, absorbance)
        ],
        "peaks": peaks,
        "publishedConstraints": {
            "requiredVisibleMaximaNm": [444, 472, 503],
            "strongestVisibleMaximumNm": 472,
            "sourceIds": ["jeffrey1997", "fernandez-pan2024"],
            "jeffreyEthanolMaximaNm": [444, 472, 503],
            "jeffreyNHexaneE1PercentAt472": E1_PERCENT_AT_472,
            "jeffreyNHexanePeakIIIOverIIBaselineCorrectedPercent": 83,
        },
        "reconstruction": {
            "method": (
                "Sum of three Gaussian visible bands. Component centers are solved by damped Newton "
                "iteration so the summed profile has zero derivative exactly at 444, 472, and 503 nm. "
                "Amplitudes are iterated to make 472 nm the 1.0 reference, 444/472 = 0.66, and the "
                "baseline-corrected 503/472 height ratio 0.83. Values are sampled every 0.5 nm."
            ),
            "sigmasNm": list(SIGMAS_NM),
            "solvedComponentCentersNm": [rounded(value) for value in centers],
            "solvedComponentAmplitudes": [rounded(value) for value in amplitudes],
            "valleyWavelengthNm": valley_nm,
            "valleyAbsorbance": rounded(valley_value / normalization),
            "achievedBaselineCorrectedThirdToSecondRatio": rounded(
                (raw_heights[2] - valley_value) / (raw_heights[1] - valley_value)
            ),
            "assumptions": [
                "No machine-readable full measured spectrum was available in the cited sources.",
                "The 0.66 first/second peak-height ratio and Gaussian widths are illustrative shape choices, not measured values.",
                "The E1% scale borrows Jeffrey's n-hexane reference value; this profile is not assigned to a measured solvent or sample.",
                "Only the three requested visible bands are modeled; the weaker near-UV band is omitted.",
            ],
        },
        "validation": {
            "strictlyIncreasingWavelength": all(
                right > left for left, right in zip(wavelengths, wavelengths[1:])
            ),
            "allFiniteAndNonnegative": all(math.isfinite(value) and value >= 0 for value in absorbance),
            "localMaximaNm": local_maxima,
            "strongestPeakNm": wavelengths[absorbance.index(max(absorbance))],
            "passed": True,
        },
        "citations": LYCOPENE_CITATIONS,
        "publishedTables": LYCOPENE_PUBLISHED_TABLES,
    }


LYCOPENE_CITATIONS = [
    {
        "id": "jeffrey1997",
        "citation": (
            "Jeffrey, S. W. (1997). Lycopene. In R. Mantoura and S. W. Wright (eds.), "
            "Phytoplankton pigments in oceanography: guidelines to modern methods. PANGAEA."
        ),
        "year": 1997,
        "url": "https://epic.awi.de/28848/1/Jef1997ad.pdf",
        "landingUrl": "https://hdl.handle.net/10013/epic.32216",
        "documentSha256": "bd2f0db0e176cd2a8694633820745c221dd33394268abc0d32abc4c9c6ea1ab5",
        "usedFor": "Published solvent maxima, E1% reference values, and the 83% baseline-corrected III/II ratio.",
    },
    {
        "id": "fernandez-pan2024",
        "citation": (
            "Fernandez-Pan, I., Horvitz, S., Ibanez, F. C., Arroqui, C., Beriain, M. J., and Virseda, P. (2024). "
            "Extra-virgin olive oil enriched with lycopene: From industrial tomato by-products to consumer. "
            "Food Science & Nutrition, 12(8), 5815-5823."
        ),
        "year": 2024,
        "doi": "10.1002/fsn3.4224",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11317748/",
        "usedFor": "Measured oil spectra explicitly reported with maxima at 444, 472, and 503 nm.",
    },
    {
        "id": "melendez-martinez2014",
        "citation": (
            "Melendez-Martinez, A. J., Paulino, M., Stinco, C. M., Mapelli-Brahm, P., and Wang, X.-D. (2014). "
            "Study of the time-course of cis/trans (Z/E) isomerization of lycopene, phytoene, and "
            "phytofluene from tomato. Journal of Agricultural and Food Chemistry, 62(51), 12399-12406."
        ),
        "year": 2014,
        "doi": "10.1021/jf5041965",
        "supplementaryDoi": "10.1021/jf5041965.s001",
        "url": "https://api.figshare.com/v2/file/download/3858544",
        "landingUrl": "https://acs.figshare.com/articles/journal_contribution/2222623",
        "documentSha256": "55e8e941696330d68d5210f4eb924d579b09cd1781c1a6746ee0edeffbb81973",
        "documentMd5": "b6dc0ca120b97acee11bf3796dc4d46f",
        "usedFor": "Actual published supplementary UV-Vis maxima table and fine-structure ratios; corroboration, not full spectral arrays.",
    },
]

LYCOPENE_PUBLISHED_TABLES = [
    {
        "sourceId": "jeffrey1997",
        "table": "UV-vis spectra",
        "rows": [
            {"solvent": "Acetone", "maximaNm": [447, 474, 506], "peakIIIOverIIBaselineCorrectedPercent": 77},
            {"solvent": "n-Hexane", "maximaNm": [444, 471, 503], "peakIIIOverIIBaselineCorrectedPercent": 83},
            {"solvent": "Ethanol", "maximaNm": [444, 472, 503], "peakIIIOverIIBaselineCorrectedPercent": None},
            {"solvent": "HPLC eluent", "maximaNm": [448, 474, 505], "peakIIIOverIIBaselineCorrectedPercent": 67},
        ],
        "specificExtinction": [
            {"solvent": "Acetone", "e1Percent": 3446, "wavelengthNm": 474},
            {"solvent": "n-Hexane", "e1Percent": 3470, "wavelengthNm": 472},
        ],
    },
    {
        "sourceId": "melendez-martinez2014",
        "table": "Supplementary Table 1",
        "rows": [
            {
                "isomer": "all-E-lycopene",
                "maximaNm": [362, 445, 473, 503],
                "peakIIIOverIIBaselineCorrectedPercent": 76.67,
                "nearUvToMainIntensityRatio": 0.11,
            },
            {
                "isomer": "5Z-lycopene",
                "maximaNm": [361, 445, 472, 503],
                "peakIIIOverIIBaselineCorrectedPercent": 75.86,
                "nearUvToMainIntensityRatio": 0.11,
            },
        ],
    },
]


def validate_outputs(outputs: dict[Path, dict[str, Any]]) -> None:
    if EGGPLANT_PATH in outputs:
        eggplant = outputs[EGGPLANT_PATH]
        partition = eggplant["sankey"]
        total = sum((Decimal(str(flow["value"])) for flow in partition["flows"]), Decimal("0"))
        if total != Decimal("100") or not partition["balanceExact"]:
            raise ValueError(f"Eggplant mass partition does not total exactly 100 g: {total}")
        if eggplant["food"]["fdcId"] != FDC_ID:
            raise ValueError("Wrong eggplant FDC ID")

    if LYCOPENE_PATH in outputs:
        lycopene = outputs[LYCOPENE_PATH]
        if lycopene["measurementStatus"] != "reconstruction_not_measurement":
            raise ValueError("Lycopene reconstruction label is missing")
        if lycopene["validation"]["localMaximaNm"] != [444.0, 472.0, 503.0]:
            raise ValueError("Required lycopene maxima are missing")
        if lycopene["validation"]["strongestPeakNm"] != 472.0:
            raise ValueError("472 nm is not the strongest lycopene maximum")
        if len(lycopene["wavelength_nm"]) != len(lycopene["absorbance"]):
            raise ValueError("Lycopene wavelength and absorbance arrays differ in length")


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def verify_lycopene_source_documents() -> None:
    for citation in LYCOPENE_CITATIONS[:1] + LYCOPENE_CITATIONS[2:]:
        request = urllib.request.Request(citation["url"], headers={"User-Agent": "HungerG-dataset-baker/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != citation["documentSha256"]:
            raise ValueError(f"Source document hash changed for {citation['id']}: {actual}")
        print(f"verified source document: {citation['id']} ({actual})")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access-date", default=DEFAULT_ACCESS_DATE, help="ISO provenance date (default: committed access date)")
    parser.add_argument("--usda-json", type=Path, help="reuse a previously downloaded FDC API response instead of fetching")
    parser.add_argument("--check", action="store_true", help="rebuild in memory and require byte-identical committed JSON")
    parser.add_argument("--eggplant-only", action="store_true", help="do not build the lycopene file")
    parser.add_argument("--lycopene-only", action="store_true", help="offline: rebuild only the lycopene file")
    parser.add_argument("--verify-source-documents", action="store_true", help="download and hash-check the two cited spectrum PDFs")
    args = parser.parse_args(argv)
    if args.eggplant_only and args.lycopene_only:
        parser.error("--eggplant-only and --lycopene-only are mutually exclusive")

    outputs: dict[Path, dict[str, Any]] = {}
    if not args.lycopene_only:
        outputs[EGGPLANT_PATH] = build_eggplant(args.access_date, args.usda_json)
    if not args.eggplant_only:
        outputs[LYCOPENE_PATH] = build_lycopene(args.access_date)
    validate_outputs(outputs)
    if args.verify_source_documents:
        verify_lycopene_source_documents()

    for path, data in outputs.items():
        rendered = render_json(data)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != rendered:
                raise ValueError(f"Generated output differs from committed file: {path}")
            print(f"verified {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, urllib.error.URLError) as error:
        print(f"bake_datasets.py: {error}", file=sys.stderr)
        raise SystemExit(1)
