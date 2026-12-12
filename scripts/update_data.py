import re
import io
import time
import requests
import pdfplumber
import pandas as pd

from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = (
    "https://misc.bpdb.gov.bd/"
    "daily-generation-archive"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "electricity_history.csv"

REGIONS = [
    "Dhaka",
    "Chattogram",
    "Rajshahi",
    "Mymensingh",
    "Sylhet",
    "Barishal",
    "Rangpur",
    "Cumilla",
    "Khulna"
]

NUMBER = r"([\d,]+(?:\.\d+)?)"

session = requests.Session()
session.verify = True

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(
    max_retries=retry_strategy
)

session.mount("https://", adapter)
session.mount("http://", adapter)

session.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Accept": "*/*"
})

# -----------------------------------
# 1. Find Summary PDF links
# -----------------------------------

def get_summary_links():

    links = set()

    for page in range(1, 7):

        response = session.get(
            BASE_URL,
            params={"page": page},
          timeout=(10, 30)
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        for link in soup.find_all("a", href=True):

            label = link.get_text(
                " ", strip=True
            ).lower()

            href = link["href"]

            if (
                "summary" in label
                or "summary" in href.lower()
            ):

                links.add(
                    urljoin(response.url, href)
                )

        time.sleep(1)

    return sorted(links)


# -----------------------------------
# 2. Extract actual electricity data
# -----------------------------------

def extract_data(text):

    start = re.search(
        r"Actual\s+data\s+of",
        text,
        re.IGNORECASE
    )

    if not start:
        return None

    text = text[start.start():]

    text = re.split(
        r"\(D\)\s*Forecast",
        text,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    def get_value(pattern):

        match = re.search(
            pattern + NUMBER,
            text,
            re.IGNORECASE
        )

        if match:
            return float(
                match.group(1).replace(",", "")
            )

        return None

    date = re.search(
        r"Actual\s+data\s+of\s+"
        r"(\d{1,2}\.\d{1,2}\.\d{2,4})",
        text,
        re.IGNORECASE
    )

    if not date:
        return None

    row = {

        "Date": pd.to_datetime(
            date.group(1),
            dayfirst=True
        ).normalize(),

        "Max. Demand at eve. peak (Generation end)":
            get_value(
                r"Max\. Demand at eve\. peak "
                r"\(Generation end\)\s*:\s*"
            ),

        "Evening-peak Generation (Generation end)":
            get_value(
                r"Evening-peak Generation "
                r"\(Generation end\)\s*:\s*"
            ),

        "Maximum Temperature in Dhaka was":
            get_value(
                r"Maximum Temperature\s*:\s*"
            ),

        "Gas/LF limitation":
            get_value(
                r"Gas/LF limitation\s*:\s*"
            ),

        "Coal supply Limitation":
            get_value(
                r"Coal supply Limitation\s*:\s*"
            ),

        "Low water level in Kaptai lake":
            get_value(
                r"Low water level in Kaptai lake\s*:\s*"
            ),

        "Plants under shut down/ maintenance":
            get_value(
                r"Plants under shut down/"
                r"\s*maintenance\s*:\s*"
            ),

        "Holiday_cat": "Unknown"
    }

    for region in REGIONS:

        pattern = (
            rf"\b{region}\s+"
            rf"{NUMBER}\s+"
            rf"{NUMBER}\s+"
            rf"{NUMBER}"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            values = [
                float(x.replace(",", ""))
                for x in match.groups()
            ]

            row[f"{region}_load"] = values[2]

        else:

            row[f"{region}_load"] = None

    return row


# -----------------------------------
# 3. Download and read PDF
# -----------------------------------

def read_pdf(url):

    response = session.get(
        url,
        timeout=(10, 30)
    )

    response.raise_for_status()

    with pdfplumber.open(
        io.BytesIO(response.content)
    ) as pdf:

        text = "\n".join(
            page.extract_text() or ""
            for page in pdf.pages
        )

    return extract_data(text)


# -----------------------------------
# 4. Validate new records
# -----------------------------------

def validate_row(row, columns):

    if row is None:
        return False

    for column in columns:

        if column not in row:
            return False

        if pd.isna(row[column]):
            return False

    demand = row[
        "Max. Demand at eve. peak (Generation end)"
    ]

    generation = row[
        "Evening-peak Generation (Generation end)"
    ]

    temperature = row[
        "Maximum Temperature in Dhaka was"
    ]

    if demand <= 0 or generation <= 0:
        return False

    if not 0 < temperature < 60:
        return False

    for region in REGIONS:

        if row[f"{region}_load"] < 0:
            return False

    today = pd.Timestamp.now(
        tz="Asia/Dhaka"
    ).tz_localize(None).normalize()

    if row["Date"] >= today:
        return False

    return True


# -----------------------------------
# 5. Update historical dataset
# -----------------------------------

def update_dataset():

    history = pd.read_csv(DATA_PATH)

    history.columns = history.columns.str.strip()

    history["Date"] = pd.to_datetime(
        history["Date"],
        errors="raise"
    ).dt.normalize()

    original_columns = history.columns.tolist()

    existing_dates = set(history["Date"])

    print("Existing records:", len(history))

    print("Latest existing date:",
          history["Date"].max())

    links = get_summary_links()

    print("Summary links found:", len(links))

    if not links:
        raise RuntimeError(
            "No Summary PDF links found."
        )

    new_rows = []

    successful_reads = 0

    for url in links:

        try:

            row = read_pdf(url)

            if not validate_row(
                row, original_columns
            ):

                print("Invalid or incomplete:", url)
                continue

            successful_reads += 1

            if row["Date"] in existing_dates:
                continue

            new_rows.append(row)

            existing_dates.add(row["Date"])

            print("New record:", row["Date"])

        except Exception as error:

            print("PDF error:", url, error)

        finally:

            time.sleep(1)

    if successful_reads == 0:

        raise RuntimeError(
            "No valid PDF records extracted."
        )

    if not new_rows:

        print("No new valid records available.")
        return

    new_data = pd.DataFrame(new_rows)

    new_data = new_data[original_columns]

    updated = pd.concat(
        [history, new_data],
        ignore_index=True
    )

    updated = (
        updated
        .drop_duplicates("Date", keep="first")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    temporary_path = DATA_PATH.with_suffix(".tmp")

    updated.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(DATA_PATH)

    print("New records:", len(new_data))

    print("Total records:", len(updated))

    print("Latest available date:",
          updated["Date"].max())

    print("Dataset updated successfully.")


# -----------------------------------
# 6. Run script
# -----------------------------------

if __name__ == "__main__":

    update_dataset()
