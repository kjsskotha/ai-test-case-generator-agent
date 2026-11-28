
import streamlit as st
import pandas as pd
import sqlite3
import json
import os
import re
from datetime import datetime
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

st.set_page_config(
    page_title="AI Test Case Generator Agent",
    page_icon="🧪",
    layout="wide"
)

DB_NAME = "test_cases.db"
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


# ---------------- DATABASE ----------------

def initialize_database():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            requirement TEXT,
            test_cases TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_history(requirement, cases):
    conn = sqlite3.connect(DB_NAME)
    conn.execute(
        """INSERT INTO history
        (requirement, test_cases, created_at)
        VALUES (?, ?, ?)""",
        (
            requirement,
            json.dumps(cases),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )
    conn.commit()
    conn.close()


def load_history():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query(
        "SELECT * FROM history ORDER BY id DESC", conn
    )
    conn.close()
    return df


def delete_history(record_id):
    conn = sqlite3.connect(DB_NAME)
    conn.execute("DELETE FROM history WHERE id=?", (record_id,))
    conn.commit()
    conn.close()


# ---------------- AI GENERATION ----------------

def generate_test_cases(requirement):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("AI service configuration is missing.")

    prompt = """
You are an expert software testing assistant.

Analyze the software requirement and generate relevant test cases.

Cover:
1. Positive scenarios
2. Negative scenarios
3. Edge cases

Do not invent rules that are not stated.
Mention assumptions clearly where necessary.
Avoid duplicate test cases.

Return only valid JSON in this format:

{
  "test_cases": [
    {
      "scenario_type": "Positive",
      "title": "Test case title",
      "preconditions": "Preconditions",
      "steps": ["Step 1", "Step 2"],
      "test_data": "Test data",
      "expected_result": "Expected result",
      "priority": "High"
    }
  ]
}

Allowed priorities: High, Medium, Low.
Allowed scenario types: Positive, Negative, Edge Case.
Generate 8 to 12 relevant test cases.
"""

    llm = ChatGroq(
        api_key=api_key,
        model=MODEL_NAME,
        temperature=0.2,
        model_kwargs={
            "response_format": {"type": "json_object"}
        }
    )

    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=requirement)
    ])

    content = response.content

    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in content
        )

    content = str(content).strip()
    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    data = json.loads(content)

    if not isinstance(data, dict) or "test_cases" not in data:
        raise ValueError("Invalid AI response.")

    cases = []
    allowed_types = ["Positive", "Negative", "Edge Case"]
    allowed_priorities = ["High", "Medium", "Low"]

    for item in data["test_cases"]:
        if not isinstance(item, dict):
            continue

        required = [
            "scenario_type", "title", "preconditions",
            "steps", "test_data", "expected_result", "priority"
        ]

        if not all(key in item for key in required):
            continue

        scenario_type = str(item["scenario_type"]).strip()
        if scenario_type not in allowed_types:
            scenario_type = "Edge Case"

        priority = str(item["priority"]).strip().capitalize()
        if priority not in allowed_priorities:
            priority = "Medium"

        steps = item["steps"]
        if isinstance(steps, list):
            steps = "\n".join(str(step) for step in steps)

        cases.append({
            "ID": f"TC-{len(cases) + 1:02d}",
            "Scenario Type": scenario_type,
            "Title": str(item["title"]),
            "Preconditions": str(item["preconditions"]),
            "Steps": str(steps),
            "Test Data": str(item["test_data"]),
            "Expected Result": str(item["expected_result"]),
            "Priority": priority
        })

    if not cases:
        raise ValueError("No valid test cases were generated.")

    return cases


# ---------------- MAIN APPLICATION ----------------

initialize_database()

st.title("🧪 AI Test Case Generator Agent")

st.write(
    "Generate software test cases automatically from "
    "simple English requirements using Artificial Intelligence."
)

st.markdown("---")

st.sidebar.title("⚙️ Settings")
st.sidebar.write("Model:", MODEL_NAME)

tab1, tab2 = st.tabs([
    "Generate Test Cases",
    "Saved History"
])


# ---------------- GENERATE TEST CASES ----------------

with tab1:
    st.subheader("Enter Software Requirement")

    requirement = st.text_area(
        "Describe your software feature:",
        placeholder=(
            "Example: A user should be able to register "
            "using name, email and password."
        ),
        height=130
    )

    if st.button("🚀 Generate Test Cases", type="primary"):
        if not requirement.strip():
            st.warning("Please enter a requirement.")
        else:
            try:
                with st.spinner("Analyzing your requirement..."):
                    cases = generate_test_cases(requirement.strip())

                st.session_state["cases"] = cases
                st.session_state["requirement"] = requirement.strip()
                st.success(f"{len(cases)} test cases generated!")

            except Exception:
                st.error(
                    "Unable to generate test cases. "
                    "Please check the application configuration "
                    "and try again."
                )

    if "cases" in st.session_state:
        st.markdown("---")
        st.subheader("Generated Test Cases")
        st.info("You can edit, add, or delete rows in the table.")

        df = pd.DataFrame(st.session_state["cases"])

        edited_df = st.data_editor(
            df,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            key="test_case_editor"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("💾 Save Test Cases"):
                records = edited_df.fillna("").to_dict(
                    orient="records"
                )
                if records:
                    save_history(
                        st.session_state["requirement"],
                        records
                    )
                    st.success("Test cases saved successfully!")
                else:
                    st.warning("No test cases available to save.")

        with col2:
            csv_data = edited_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download CSV",
                data=csv_data,
                file_name="test_cases.csv",
                mime="text/csv"
            )

        with col3:
            if st.button("🗑️ Clear Results"):
                st.session_state.pop("cases", None)
                st.session_state.pop("requirement", None)
                st.rerun()


# ---------------- SAVED HISTORY ----------------

with tab2:
    st.subheader("Previously Saved Test Cases")

    history = load_history()

    if history.empty:
        st.info("No saved history available.")
    else:
        st.dataframe(
            history[["id", "requirement", "created_at"]],
            use_container_width=True,
            hide_index=True
        )

        selected_id = st.selectbox(
            "Select a history record:",
            history["id"].tolist()
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("📂 Load Test Cases"):
                conn = sqlite3.connect(DB_NAME)
                result = conn.execute(
                    "SELECT requirement, test_cases "
                    "FROM history WHERE id=?",
                    (selected_id,)
                ).fetchone()
                conn.close()

                if result:
                    st.session_state["requirement"] = result[0]
                    st.session_state["cases"] = json.loads(result[1])
                    st.success(
                        "Test cases loaded. Open the Generate tab."
                    )

        with col2:
            if st.button("🗑️ Delete History"):
                delete_history(selected_id)
                st.success("History deleted.")
                st.rerun()


# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "AI Test Case Generator Agent | "
    "Xpert Champs AI Engineering Internship"
)

st.warning(
    "AI-generated test cases must be reviewed by a human tester "
    "before actual software testing."
)
