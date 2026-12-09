
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone


# ============================================
# DATABASE CONFIGURATION
# ============================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_DIR = BASE_DIR / "database"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = DATABASE_DIR / "student_queries.db"


# ============================================
# DATABASE CONNECTION
# ============================================

def get_connection():

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def current_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")


# ============================================
# INITIALISE DATABASE
# ============================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS inquiries (

                inquiry_id TEXT PRIMARY KEY,

                query TEXT NOT NULL,

                predicted_category TEXT NOT NULL,

                confidence REAL NOT NULL,

                assigned_department TEXT,

                status TEXT NOT NULL DEFAULT 'Pending',

                reviewed_category TEXT,

                staff_notes TEXT,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL

            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_inquiries_status
            ON inquiries(status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_inquiries_category
            ON inquiries(predicted_category)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_inquiries_created
            ON inquiries(created_at)
        """)


# ============================================
# SAVE NEW INQUIRY
# ============================================

def save_inquiry(
    query,
    predicted_category,
    confidence
):

    inquiry_id = "INQ-" + uuid.uuid4().hex[:10].upper()

    timestamp = current_timestamp()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO inquiries (
                inquiry_id,
                query,
                predicted_category,
                confidence,
                assigned_department,
                status,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            inquiry_id,
            query.strip(),
            predicted_category,
            float(confidence),
            predicted_category,
            "Pending",
            timestamp,
            timestamp
        ))

    return inquiry_id


# ============================================
# RETRIEVE ALL INQUIRIES
# ============================================

def get_all_inquiries():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM inquiries
            ORDER BY created_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


# ============================================
# RETRIEVE SINGLE INQUIRY
# ============================================

def get_inquiry(inquiry_id):

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM inquiries
            WHERE inquiry_id = ?
        """, (inquiry_id,)).fetchone()

    return dict(row) if row else None


# ============================================
# UPDATE INQUIRY STATUS AND REVIEW
# ============================================

VALID_STATUSES = {
    "Pending",
    "Assigned",
    "In Progress",
    "Resolved"
}


def update_inquiry(
    inquiry_id,
    status,
    reviewed_category=None,
    assigned_department=None,
    staff_notes=None
):

    if status not in VALID_STATUSES:

        raise ValueError("Invalid inquiry status.")

    timestamp = current_timestamp()

    with get_connection() as connection:

        cursor = connection.execute("""
            UPDATE inquiries

            SET
                status = ?,
                reviewed_category = ?,
                assigned_department = ?,
                staff_notes = ?,
                updated_at = ?

            WHERE inquiry_id = ?

        """, (
            status,
            reviewed_category,
            assigned_department,
            staff_notes,
            timestamp,
            inquiry_id
        ))

        if cursor.rowcount == 0:

            raise ValueError("Inquiry not found.")


# ============================================
# DATABASE STATISTICS
# ============================================

def get_statistics():

    with get_connection() as connection:

        total = connection.execute("""
            SELECT COUNT(*)
            FROM inquiries
        """).fetchone()[0]

        pending = connection.execute("""
            SELECT COUNT(*)
            FROM inquiries
            WHERE status = 'Pending'
        """).fetchone()[0]

        in_progress = connection.execute("""
            SELECT COUNT(*)
            FROM inquiries
            WHERE status = 'In Progress'
        """).fetchone()[0]

        resolved = connection.execute("""
            SELECT COUNT(*)
            FROM inquiries
            WHERE status = 'Resolved'
        """).fetchone()[0]

    return {
        "total": total,
        "pending": pending,
        "in_progress": in_progress,
        "resolved": resolved
    }


# ============================================
# CATEGORY STATISTICS
# ============================================

def get_category_statistics():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                COALESCE(reviewed_category, predicted_category)
                    AS category,
                COUNT(*) AS total

            FROM inquiries

            GROUP BY category

            ORDER BY total DESC
        """).fetchall()

    return [dict(row) for row in rows]


# ============================================
# DELETE INQUIRY
# ============================================

def delete_inquiry(inquiry_id):

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM inquiries
            WHERE inquiry_id = ?
        """, (inquiry_id,))

        if cursor.rowcount == 0:

            raise ValueError("Inquiry not found.")
