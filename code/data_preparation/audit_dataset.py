"""Run 'python audit_dataset.py' beside export.csv to regenerate stage1.md."""

import csv
from collections import Counter
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = "https://catalog.data.gov/dataset/assessor-archived-05-11-2022-residential-sales-data"

# Physical and location attributes are candidates, subject to historical availability.
CANDIDATES = """Property Class|Neighborhood Code|Land Square Feet|Town Code|Type of Residence|Apartments|Wall Material|Roof Material|Rooms|Bedrooms|Basement|Basement Finish|Central Heating|Other Heating|Central Air|Fireplaces|Attic Type|Attic Finish|Half Baths|Design Plan|Cathedral Ceiling|Construction Quality|Renovation|Site Desirability|Garage 1 Size|Garage 1 Material|Garage 1 Attachment|Garage 1 Area|Garage 2 Size|Garage 2 Material|Garage 2 Attachment|Garage 2 Area|Porch|Other Improvements|Building Square Feet|Repair Condition|Number of Commercial Units|Longitude|Latitude|Census Tract|Full Baths|Age|Use|Number of Units|Percent Ownership|Multi-Family Indicator|Large Lot|Condition, Desirability and Utility|O'Hare Noise|Floodplain|Road Proximity""".split("|")


def audit():
    deeds = Counter()
    single_parcel_deeds = set()
    flagged_deeds = set()
    parcels = set()
    years = Counter()
    present = Counter()
    first_values = {}
    varying = set()
    earliest, latest = date.max, date.min
    total = valid = 0
    with (ROOT / "export.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        for row in reader:
            total += 1
            try:
                price = float(row["Sale Price"].replace("$", "").replace(",", ""))
                month, day, year = map(int, row["Sale Date"].split("/"))
                sold = date(year, month, day)
            except (ValueError, AttributeError):
                continue
            if price <= 0 or not row["PIN"] or not row["Deed No."]:
                continue
            valid += 1
            deed = row["Deed No."]
            deeds[deed] += 1
            if row["Multi Property Indicator"] == "0":
                single_parcel_deeds.add(deed)
            else:
                flagged_deeds.add(deed)
            parcels.add(row["PIN"])
            years[sold.year] += 1
            earliest, latest = min(earliest, sold), max(latest, sold)
            for field in CANDIDATES:
                value = row[field].strip()
                if value:
                    present[field] += 1
                    if value != first_values.setdefault(field, value):
                        varying.add(field)

    singletons = sum(deeds[d] == 1 for d in single_parcel_deeds - flagged_deeds)
    report = [
        "# Stage 1 · Cook County residential sales", "",
        f"Source: [Cook County Assessor via Data.gov]({SOURCE}). "
        "The county describes the archive as arm’s-length residential sales for selected property classes. "
        "Coverage is historical. Public access is documented on the catalog page.", "",
        "Objective: estimate the sale price in nominal US dollars immediately before a transaction in a known Cook County neighbourhood. "
        "Sale Price is the outcome. Use Sale Date to order observations and derive calendar features.", "",
        f"The export contains {total:,} rows and {len(columns)} columns. "
        f"{valid:,} rows have a positive price, valid date, parcel ID and deed number. "
        f"These span {earliest} through {latest}, {len(parcels):,} distinct parcels and {len(deeds):,} distinct deed numbers. "
        f"{singletons:,} deeds appear once among those valid rows and carry a single-property indicator of zero.", "",
        "A parcel can sell repeatedly, and a deed can cover several parcels. "
        "Keep PIN and deed number as text for grouping. A bundled sale price should never be assigned independently to each parcel.", "",
        "## Candidate predictors", "",
        f"{len(varying)} of {len(CANDIDATES)} proposed physical and geographic fields have multiple observed values. "
        "Counts below exclude blanks only. A recorded code can still mean unknown or inapplicable. "
        "The export supplies no per-field publication timestamps. Verify the historical vintage of mutable characteristics "
        "before admitting them to the model. Calendar month and year can also be derived from the valuation date.", "",
        "| Field | Populated valid-sale rows | Varies |", "|---|---:|---|",
        *[f"| {f} | {present[f]:,} | {'yes' if f in varying else 'no'} |" for f in CANDIDATES], "",
        "## Fields outside the candidate list", "",
        "Reserve sale price for evaluation and IDs for record linkage. Exclude Most Recent Sale and Pure Market Filter "
        "from inputs because they describe transaction selection or history retrospectively. Hold out the assessor estimates "
        "because their pre-sale availability is unverified. Recompute any required transformations from eligible inputs.", "",
        ", ".join(f for f in columns if f not in CANDIDATES), "",
        "## Valid rows by sale year", "", "| Year | Rows |", "|---|---:|",
        *[f"| {y} | {years[y]:,} |" for y in sorted(years)], "",
        "Reproduce from the project directory with `python audit_dataset.py` (Python standard library).",
    ]
    (ROOT / "stage1.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit()
