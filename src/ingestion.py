# Contributor : Salini M/salini-m-cs26
# Reviewer : Rishu Rajesh/ rishurajeshcs26
# Data ingestion module
import csv
VALID_LANGUAGES = {
    "Arabic", "Danish", "Dutch", "English",
    "French", "German", "Greek", "Hindi",
    "Italian", "Kannada", "Malayalam", "Portugeese",
    "Russian", "Spanish", "Sweedish", "Tamil", "Turkish"
}


def get_rejection_reason(text, language):
    """
    Check a record and return its rejection reason.

    Args:
        text: Input text from the dataset.
        language: Language label of the record.

    Returns:
        A rejection reason string if invalid, otherwise None.
    """
    if text is None or text.strip() == "":
        return "Empty text"

    if len(text) < 5:
        return "Text shorter than 5 characters"

    if language not in VALID_LANGUAGES:
        return "Unrecognised language label"

    return None


def ingest_dataset(input_file, clean_file, audit_file):
    """
    Read, validate, and export a language-detection CSV dataset.

    Args:
        input_file: Path to the raw CSV file.
        clean_file: Path for the cleaned CSV output.
        audit_file: Path for the audit log.

    Returns:
        Dictionary containing valid and invalid record counts.

    """
    valid_records = []
    audit_entries = []

    required_columns = {"Text", "Language"}

    with open(input_file, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if not required_columns.issubset(reader.fieldnames or []):
            raise KeyError("Required CSV columns are missing")

        for record_number, row in enumerate(reader, start=1):

            if row is None:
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
                    "Record": record_number,
                    "Language": language or "",
                    "Text": text or "",
                    "Reason": reason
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
                f"Record: {entry['Record']}\n"
                f"Language: {entry['Language']}\n"
                f"Text: {entry['Text']}\n"
                f"Reason: {entry['Reason']}\n"
            )

    return {
        "valid_records": len(valid_records),
        "invalid_records": len(audit_entries)
    }
