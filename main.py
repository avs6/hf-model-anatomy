import sys
from pathlib import Path
from streamlit.web import cli as stcli

def main():
    """
    Entry point for the application.
    Resolves the absolute path to the streamlit app and runs it via the CLI.
    """
    # Resolve the path to the actual streamlit app file
    # We assume 'app/streamlit_app.py' is relative to this main.py file
    app_path = Path(__file__).parent / "app" / "streamlit_app.py"

    if not app_path.exists():
        print(f"Error: Could not find Streamlit app at {app_path}")
        sys.exit(1)

    # Prepare arguments for the streamlit run command
    # Equivalent to: streamlit run app/streamlit_app.py
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.port=3600",
        "--server.address=0.0.0.0",
        "--global.developmentMode=false"
    ]

    # Invoke Streamlit
    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
