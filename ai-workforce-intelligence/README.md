# AI Workforce Intelligence & Skill Gap Simulator

A job-oriented Data Science + ML + GenAI + RAG + Agentic AI project.

## Planned modules
- Job market data analysis
- Skill demand analysis
- Resume skill extraction
- Skill gap analysis
- ML role/skill matching
- GenAI recommendations
- RAG learning assistant
- Agentic career workflow
- What-If career/skill simulator
- Progress tracking

## Development
Main coding environment: VS Code.

## Run locally on Windows

Use the included `start_project.bat` file from the project root. It starts the
FastAPI server using the project's virtual environment and opens the application
at <http://127.0.0.1:8000/ui/>.

To run it from the VS Code terminal:

```powershell
.\start_project.bat
```

Keep the terminal window open while using the application. To stop the server,
press `Ctrl+C` in that window.

If the virtual environment does not exist yet, create it and install the
backend dependencies once:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### Manual server commands

If you prefer to start the server without the launcher:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

The server will be available at:

- Web application: <http://127.0.0.1:8000/ui/>
- API root: <http://127.0.0.1:8000/>
- Health check: <http://127.0.0.1:8000/health>

To verify the server from PowerShell:

```powershell
curl.exe http://127.0.0.1:8000/health
```

The expected response is:

```json
{"status":"healthy"}
```

Leave the server terminal running while using the application. Press `Ctrl+C`
in that terminal to stop the server.
