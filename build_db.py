
import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
OUTPUT_DIR = "outputs"

os.makedirs("data", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def connect_db():
    """Open a SQLite connection with foreign-key enforcement enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def clean_value(value):
    """Convert empty CSV values to SQL NULL."""
    if value is None or str(value).strip() == "":
        return None
    return value


def to_int(value):
    """Convert CSV values to integers."""
    return int(float(value))


def insert_rows(conn, table, rows):
    """Insert a list of dictionaries into a table."""
    if not rows:
        return

    columns = list(rows[0].keys())
    column_sql = ", ".join(f'"{col}"' for col in columns)
    placeholders = ", ".join("?" for _ in columns)

    sql = f'INSERT INTO "{table}" ({column_sql}) VALUES ({placeholders})'

    values = [
        tuple(row[column] for column in columns)
        for row in rows
    ]

    conn.executemany(sql, values)


def load_database():
    """Create the database and load all five tables."""

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = connect_db()

    try:
        with open("schema.sql", "r", encoding="utf-8") as file:
            schema_sql = file.read()

        conn.executescript(schema_sql)

        # --------------------------------------------------
        # 1. Load plans
        # --------------------------------------------------

        plans_df = pd.read_csv(
            "data/plans.csv",
            dtype=str,
            keep_default_na=False
        )

        plans = plans_df[
            ["plan_id", "plan_name", "line"]
        ].to_dict("records")

        insert_rows(conn, "plans", plans)

        # --------------------------------------------------
        # 2. Load agents
        # --------------------------------------------------

        agents_df = pd.read_csv(
            "data/agents.csv",
            dtype=str,
            keep_default_na=False
        )

        agents = agents_df[
            ["agent_id", "agent_name"]
        ].to_dict("records")

        insert_rows(conn, "agents", agents)

        # --------------------------------------------------
        # 3. Load subscribers
        # --------------------------------------------------

        subscribers_df = pd.read_csv(
            "data/clean/subscribers.csv",
            dtype=str,
            keep_default_na=False
        )

        subscriber_columns = [
            "subscriber_id",
            "name",
            "phone",
            "city",
            "plan_id",
            "contract",
            "tenure_months",
            "monthly_charges_inr",
            "support_calls_30d",
            "autopay",
            "signup_date",
            "cancellation_reason",
            "retention_offer_declined",
            "churned"
        ]

        subscribers_df = subscribers_df[subscriber_columns].copy()

        subscribers = []

        for _, row in subscribers_df.iterrows():

            autopay_value = row["autopay"].strip().lower()

            if autopay_value == "yes":
                autopay = 1
            elif autopay_value == "no":
                autopay = 0
            else:
                raise ValueError(
                    f"Unexpected autopay value: {row['autopay']}"
                )

            subscribers.append({
                "subscriber_id": row["subscriber_id"],
                "name": row["name"],
                "phone": row["phone"],
                "city": row["city"],
                "plan_id": row["plan_id"],
                "contract": row["contract"],
                "tenure_months": to_int(row["tenure_months"]),
                "monthly_charges_inr": float(row["monthly_charges_inr"]),
                "support_calls_30d": to_int(row["support_calls_30d"]),
                "autopay": autopay,
                "signup_date": clean_value(row["signup_date"]),
                "cancellation_reason": clean_value(row["cancellation_reason"]),
                "retention_offer_declined": to_int(
                    row["retention_offer_declined"]
                ),
                "churned": to_int(row["churned"])
            })

        # country is omitted so the database default is applied.
        insert_rows(conn, "subscribers", subscribers)

        # --------------------------------------------------
        # 4. Load tickets
        # --------------------------------------------------

        tickets_df = pd.read_csv(
            "data/clean/tickets.csv",
            dtype=str,
            keep_default_na=False
        )

        ticket_columns = [
            "ticket_id",
            "subscriber_id",
            "created_at",
            "category",
            "channel",
            "priority",
            "city",
            "agent_id",
            "resolution_hours",
            "text"
        ]

        tickets_df = tickets_df[ticket_columns].copy()

        tickets = []

        for _, row in tickets_df.iterrows():
            tickets.append({
                "ticket_id": row["ticket_id"],
                "subscriber_id": row["subscriber_id"],
                "created_at": row["created_at"],
                "category": row["category"],
                "channel": row["channel"],
                "priority": row["priority"],
                "city": row["city"],
                "agent_id": row["agent_id"],
                "resolution_hours": (
                    None
                    if row["resolution_hours"].strip() == ""
                    else float(row["resolution_hours"])
                ),
                "text": row["text"]
            })

        insert_rows(conn, "tickets", tickets)

        # --------------------------------------------------
        # 5. Load monthly usage
        # --------------------------------------------------

        usage_df = pd.read_csv(
            "data/clean/monthly_usage.csv",
            dtype=str,
            keep_default_na=False
        )

        usage = []

        for _, row in usage_df.iterrows():
            usage.append({
                "subscriber_id": row["subscriber_id"],
                "month": row["month"],
                "data_gb": float(row["data_gb"])
            })

        insert_rows(conn, "monthly_usage", usage)

        conn.commit()

        print("All five tables loaded successfully.")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def write_database_counts():
    """Write the number of rows in each database table."""

    conn = connect_db()

    try:
        tables = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage"
        ]

        results = []

        for table in tables:
            count = conn.execute(
                f'SELECT COUNT(*) FROM "{table}"'
            ).fetchone()[0]

            results.append({
                "table": table,
                "rows": count
            })

        pd.DataFrame(results).to_csv(
            f"{OUTPUT_DIR}/db_counts.csv",
            index=False
        )

        print("\nDatabase row counts:")
        print(pd.DataFrame(results).to_string(index=False))

    finally:
        conn.close()


def run_constraint_test(conn, test_name, sql, values):
    """Run one constraint test and roll back its insert."""

    savepoint = f"test_{test_name}"
    conn.execute(f"SAVEPOINT {savepoint}")

    try:
        conn.execute(sql, values)

        result = {
            "test": test_name,
            "raised": False,
            "message": "No IntegrityError raised"
        }

    except sqlite3.IntegrityError as error:

        result = {
            "test": test_name,
            "raised": True,
            "message": str(error)
        }

    finally:
        conn.execute(f"ROLLBACK TO {savepoint}")
        conn.execute(f"RELEASE {savepoint}")

    return result


def run_constraint_tests():
    """Test foreign keys, primary keys, unique and NOT NULL constraints."""

    conn = connect_db()
    results = []

    try:
        # Get a valid subscriber as a template.
        existing = conn.execute("""
            SELECT
                subscriber_id,
                name,
                phone,
                city,
                plan_id,
                contract,
                tenure_months,
                monthly_charges_inr,
                support_calls_30d,
                autopay,
                signup_date,
                cancellation_reason,
                retention_offer_declined,
                churned
            FROM subscribers
            WHERE subscriber_id = 'S0001'
        """).fetchone()

        if existing is None:
            raise RuntimeError("Subscriber S0001 was not found.")

        subscriber_columns = [
            "subscriber_id",
            "name",
            "phone",
            "city",
            "plan_id",
            "contract",
            "tenure_months",
            "monthly_charges_inr",
            "support_calls_30d",
            "autopay",
            "signup_date",
            "cancellation_reason",
            "retention_offer_declined",
            "churned"
        ]

        base = dict(zip(subscriber_columns, existing))

        subscriber_insert_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id,
                contract, tenure_months, monthly_charges_inr,
                support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        def subscriber_values(changes):
            row = base.copy()
            row.update(changes)
            return tuple(row[column] for column in subscriber_columns)

        # --------------------------------------------------
        # Test 1: Unknown plan foreign key
        # --------------------------------------------------

        results.append(run_constraint_test(
            conn,
            "fk_unknown_plan",
            subscriber_insert_sql,
            subscriber_values({
                "subscriber_id": "TEST_FK_PLAN",
                "phone": "9999999001",
                "plan_id": "P99"
            })
        ))

        # --------------------------------------------------
        # Test 2: Duplicate primary key
        # --------------------------------------------------

        results.append(run_constraint_test(
            conn,
            "pk_duplicate",
            subscriber_insert_sql,
            subscriber_values({
                "phone": "9999999002"
            })
        ))

        # --------------------------------------------------
        # Test 3: Duplicate phone number
        # --------------------------------------------------

        results.append(run_constraint_test(
            conn,
            "unique_phone",
            subscriber_insert_sql,
            subscriber_values({
                "subscriber_id": "TEST_UNIQUE_PHONE"
            })
        ))

        # --------------------------------------------------
        # Test 4: NULL subscriber name
        # --------------------------------------------------

        results.append(run_constraint_test(
            conn,
            "not_null_name",
            subscriber_insert_sql,
            subscriber_values({
                "subscriber_id": "TEST_NULL_NAME",
                "phone": "9999999003",
                "name": None
            })
        ))

        # --------------------------------------------------
        # Test 5: Unknown subscriber foreign key in tickets
        # --------------------------------------------------

        ticket_insert_sql = """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id,
                resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        agent_id = conn.execute(
            "SELECT agent_id FROM agents LIMIT 1"
        ).fetchone()[0]

        results.append(run_constraint_test(
            conn,
            "fk_unknown_subscriber",
            ticket_insert_sql,
            (
                "TEST_TICKET",
                "S9999",
                "2026-01-01T10:00:00",
                "Billing",
                "Phone",
                "Low",
                "Delhi",
                agent_id,
                2.0,
                "Constraint test"
            )
        ))

        # --------------------------------------------------
        # Test 6: Database defaults
        # --------------------------------------------------

        conn.execute("SAVEPOINT test_defaults")

        conn.execute("""
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id,
                contract, tenure_months, monthly_charges_inr,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            "TEST_DEFAULTS",
            "Default Test",
            "9999999004",
            base["city"],
            base["plan_id"],
            base["contract"],
            base["tenure_months"],
            base["monthly_charges_inr"],
            base["autopay"],
            base["signup_date"],
            base["cancellation_reason"],
            base["retention_offer_declined"],
            base["churned"]
        ))

        default_values = conn.execute("""
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'TEST_DEFAULTS'
        """).fetchone()

        default_message = (
            f"country={default_values[0]};"
            f"support_calls_30d={default_values[1]}"
        )

        results.append({
            "test": "defaults",
            "raised": False,
            "message": default_message
        })

        conn.execute("ROLLBACK TO test_defaults")
        conn.execute("RELEASE test_defaults")

        # --------------------------------------------------
        # Save constraint test report
        # --------------------------------------------------

        pd.DataFrame(results).to_csv(
            f"{OUTPUT_DIR}/constraint_tests.csv",
            index=False
        )

        print("\nConstraint test results:")
        print(pd.DataFrame(results).to_string(index=False))

    finally:
        conn.close()


if __name__ == "__main__":

    load_database()

    write_database_counts()

    run_constraint_tests()

    print("\nPART B DATABASE BUILD COMPLETED.")
