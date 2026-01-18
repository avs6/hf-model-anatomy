# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Set environment variables to prevent Python from writing .pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /app

# Install system dependencies (minimal)
# curl is helpful for healthchecks, build-essential may be needed for some python extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv (The Python package manager you mentioned)
# It is significantly faster than pip
RUN pip install uv

# Copy only the dependency files first to leverage Docker cache
COPY pyproject.toml uv.lock requirements.txt ./

# Install dependencies
# We use --system to install into the container's main Python environment (no venv needed inside Docker)
# If 'requirements.txt' is your source of truth:
RUN uv pip install --system -r requirements.txt

# Alternative: If you want to install strictly from uv.lock instead, comment out the line above and use:
# RUN uv pip install --system .

# Copy the rest of the application code
COPY . .

# Expose the port your app runs on
# (Streamlit defaults to 8501, Change if your main.py uses a different port)
EXPOSE 8501

# Run the application
# If main.py is a wrapper that launches streamlit:
CMD ["python", "main.py"]

# If main.py IS the streamlit app, replace the CMD above with:
# CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]