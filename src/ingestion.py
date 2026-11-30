<<<<<<< HEAD
# Contributor : Salini M/salini-m-cs26
# Reviewer : Rishu Rajesh/ rishurajeshcs26
# Data ingestion module


=======
# ingestion 
>>>>>>> origin/main
import csv
from datetime import datetime


VALID_LANGUAGES = {
    "Arabic", "Danish", "Dutch", "English",
    "French", "German", "Greek", "Hindi",
    "Italian", "Kannada", "Malayalam", "Portugeese",
    "Russian", "Spanish", "Sweedish", "Tamil", "Turkish"
}


def get_rejection_reason(text, language):
<<<<<<< HEAD
    """Return the reason a record is invalid, or None if it is valid."""

=======
>>>>>>> origin/main
    if text is None or text.strip() == "":
        return "Empty text"

    if len(text) < 5:
        return "Text shorter than 5 characters"

    if language not in VALID_LANGUAGES:
        return "Unrecognised language label"

    return None


def ingest_dataset(input_file, clean_file, audit_file):
<<<<<<< HEAD
    """Read, validate, and export a language-detection CSV dataset."""

=======
>>>>>>> origin/main
    valid_records = []
    audit_entries = []

    required_columns = {"Text", "Language"}

    try:
        file = open(input_file, "r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Input CSV file not found: {input_file}"
        ) from error

    with file:
        try:
            reader = csv.DictReader(file)

            if not required_columns.issubset(reader.fieldnames or []):
                raise KeyError("Required CSV columns are missing")

            for record_number, row in enumerate(reader, start=1):

                if row is None:
                    continue

                if None in row:
                    audit_entries.append({
                        "Timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Record": record_number,
                        "Language": row.get("Language") or "",
                        "Text": row.get("Text") or "",
                        "Reason": "Unexpected extra column values"
                    })
                    continue

                text = row.get("Text")
                language = row.get("Language")

                if text is None or language is None:
                    reason = "Missing text or language value"
                else:
                    reason = get_rejection_reason(text, language)

                if reason is None:
                    valid_records.append({
                        "Text": text,
                        "Language": language
                    })
                else:
                    audit_entries.append({
                        "Timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Record": record_number,
                        "Language": language or "",
                        "Text": text or "",
                        "Reason": reason
                    })

        except UnicodeDecodeError:
            audit_entries.append({
                "Timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Record": "File-level",
                "Language": "",
                "Text": "",
                "Reason": "Corrupted file encoding (invalid UTF-8)"
            })

    with open(clean_file, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["Text", "Language"]
        )

        writer.writeheader()
        writer.writerows(valid_records)

    with open(audit_file, "w", encoding="utf-8") as output:
        for entry in audit_entries:
            output.write(
                f"Timestamp: {entry['Timestamp']}\n"
                f"Record: {entry['Record']}\n"
                f"Language: {entry['Language']}\n"
                f"Text: {entry['Text']}\n"
                f"Reason: {entry['Reason']}\n\n"
            )

    return {
        "valid_records": len(valid_records),
        "invalid_records": len(audit_entries)
    }
