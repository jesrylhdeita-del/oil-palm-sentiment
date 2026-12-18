"""Read an uploaded CSV or Excel file into the tables the dashboard analyses.

The header row may sit below a title (as in the study's Excel workbook), and a
workbook may keep the open-ended answers, the manual labels and the close-ended
counts on separate sheets: each table is found by its column names.
"""
import csv
import io
import re

import openpyxl

from sentiment import LABELS, LIKERT

ANSWER_COLUMNS = ("q1_response", "q2_response")
MANUAL_COLUMNS = ("respondent_id", "q1_manual", "q2_manual")
CLOSE_COLUMNS = ("statement",) + tuple(k for k, _ in LIKERT)
HEADER_SEARCH_ROWS = 10  # titles and notes may sit above the header row


def column_name(cell):
    """'Q1 Response' -> 'q1_response', 'Very Good' -> 'very_good', 'No.' -> 'no'."""
    return re.sub(r"[^a-z0-9]+", "_", str(cell).lower()).strip("_")


def read_grids(data, filename):
    """Every sheet of the file as a list of rows of text cells."""
    if filename.lower().endswith(".csv"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252")  # CSV saved by Excel on Windows
        return [list(csv.reader(io.StringIO(text)))]
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    return [[["" if c is None else str(c) for c in row] for row in sheet.iter_rows(values_only=True)]
            for sheet in book.worksheets]


def as_record(header, row):
    record = {}
    for key, value in zip(header, row):
        record.setdefault(key, str(value).strip())  # first column wins if a name repeats
    return record


def find_table(grids, required):
    """Rows (as dicts) under the first header row that has all the required columns."""
    for grid in grids:
        for i, row in enumerate(grid[:HEADER_SEARCH_ROWS]):
            header = [column_name(c) for c in row]
            if set(required) <= set(header):
                return [as_record(header, r) for r in grid[i + 1:]]
    return None


def manual_label(text):
    text = text.strip().capitalize()
    return text if text in LABELS else ""


def clean_answers(rows, manual_rows):
    """Skip empty rows, number respondents that have no ID, and take the manual
    labels from the answers table or from a separate sheet (matched by ID)."""
    manual = {r["respondent_id"]: r for r in manual_rows or [] if r.get("respondent_id")}
    out = []
    for r in rows:
        if not (r.get("q1_response") or r.get("q2_response")):
            continue
        rid = r.get("respondent_id") or f"R{len(out) + 1:03d}"
        labels = manual.get(rid, r)
        out.append({"respondent_id": rid,
                    **{f"{q}_response": r.get(f"{q}_response", "") for q in ("q1", "q2")},
                    **{f"{q}_manual": manual_label(labels.get(f"{q}_manual", "")) for q in ("q1", "q2")}})
    if not out:
        raise ValueError("The open-ended table has no answers.")
    return out


def whole_number(text):
    value = float(text or 0)
    if value < 0 or not value.is_integer():
        raise ValueError(text)
    return int(value)


def clean_close(rows):
    """Statements with whole-number counts. Rows without a statement (TOTAL, notes) are skipped."""
    out = []
    for r in rows:
        if not r.get("statement"):
            continue
        n = len(out) + 1
        try:
            counts = {k: whole_number(r.get(k, "")) for k, _ in LIKERT}
        except ValueError:
            raise ValueError(f"Close-ended statement {n}: the counts must be whole numbers.") from None
        if not sum(counts.values()):
            raise ValueError(f"Close-ended statement {n} has no ratings.")
        out.append({"no": n, "statement": r["statement"], **counts})
    if not out:
        raise ValueError("The close-ended table has no statements.")
    return out


def parse_upload(data, filename):
    """(answers, close_ended) found in the file; either is None if the file lacks
    that table. Raises ValueError with a message meant for the user."""
    grids = read_grids(data, filename)
    answers, close = find_table(grids, ANSWER_COLUMNS), find_table(grids, CLOSE_COLUMNS)
    if answers is None and close is None:
        raise ValueError("No table found. The header row needs the columns q1_response and q2_response "
                         "(open-ended answers) or statement, very_good, good, neutral, poor, very_poor "
                         "(close-ended counts).")
    return (None if answers is None else clean_answers(answers, find_table(grids, MANUAL_COLUMNS)),
            None if close is None else clean_close(close))
