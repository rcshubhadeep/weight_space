"""Check Qwen SQL generation on six authored practice questions over two Spider databases."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from examples.family import Teacher

CASES = {
    "concert_singer": [
        ("How many concert venues are there?", "SELECT COUNT(*) FROM stadium"),
        ("List venue names in descending capacity, breaking ties by name.", "SELECT Name FROM stadium ORDER BY Capacity DESC, Name"),
        ("List each concert name and its venue name, sorted by concert ID.", "SELECT c.concert_Name, s.Name FROM concert c JOIN stadium s ON c.Stadium_ID=s.Stadium_ID ORDER BY c.concert_ID"),
    ],
    "pets_1": [
        ("How many pet ownership records are there?", "SELECT COUNT(*) FROM Has_Pet"),
        ("List the distinct types of pet in alphabetical order.", "SELECT DISTINCT PetType FROM Pets ORDER BY PetType"),
        ("List the surname of each student and type of each pet they own, ordered by student ID then pet ID.", "SELECT s.LName, p.PetType FROM Student s JOIN Has_Pet h ON s.StuID=h.StuID JOIN Pets p ON h.PetID=p.PetID ORDER BY s.StuID,p.PetID"),
    ],
}


@torch.inference_mode()
def main():
    root = Path("artifacts/spider")
    teacher = Teacher(Path("artifacts/qwen2.5-1.5b-instruct"), "cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    for name, cases in CASES.items():
        db = root / (name + ".sqlite")
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            ddl = "\n".join(r[0] for r in conn.execute("SELECT sql FROM sqlite_schema WHERE type='table' ORDER BY name"))
            rows = []
            for question, reference in cases:
                expected = conn.execute(reference).fetchall()
                row = {"question": question, "reference": reference, "expected": expected}
                for arm, context in [("no_schema", ""), ("schema", ddl)]:
                    prompt = f"Write one SQLite SELECT query. Return SQL only.\n{context}\nQuestion: {question}"
                    text = teacher.tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True)
                    tokens = teacher.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(teacher.device)
                    ids = teacher.model.generate(**tokens, do_sample=False, max_new_tokens=180)
                    raw = teacher.tokenizer.decode(ids[0,tokens.input_ids.shape[1]:], skip_special_tokens=True).strip()
                    query = raw
                    query = re.sub(r"^\x60{3}(?:sql|sqlite)?\s*|\s*\x60{3}$", "", query, flags=re.I)
                    error = None
                    try:
                        if not re.match(r"^SELECT\b", query, flags=re.I):
                            raise ValueError("Expected one SELECT")
                        answer = conn.execute(query).fetchall()
                    except (ValueError, sqlite3.Error) as exc:
                        error, answer = str(exc), None
                    row[arm] = dict(raw=raw, correct=answer==expected, error=error)
                rows.append(row)
            report[name] = dict(database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(), cases=rows)
    out = Path("results/spider_schema_baseline")
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print({arm: sum(r[arm]["correct"] for db in report.values() for r in db["cases"]) for arm in ("no_schema", "schema")})


if __name__ == "__main__":
    main()
