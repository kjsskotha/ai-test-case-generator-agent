# AI Test Case Generator Agent

An AI-powered application that generates software test cases from plain-English requirements.

## Technologies Used
- Python
- Streamlit
- Ollama
- Llama 3.2
- LangChain
- SQLite
- Pandas

## Features
- Generate positive, negative, and edge test cases.
- Edit and delete generated test cases.
- Save and view test case history.
- Export test cases as CSV.

## Run Locally
Install dependencies:

```bash
pip install -r requirements.txt
```

Start Ollama and download the model:

```bash
ollama pull llama3.2
```

Run the application:

```bash
streamlit run app.py
```
