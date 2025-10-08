# app.py

import os
import subprocess
import sys

# Install dependencies
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

# Run Django migrations (good practice)
subprocess.run([sys.executable, "manage.py", "migrate"])

# Start the Django development server using the PORT provided by Hugging Face
port = os.environ.get("PORT", 8000)
subprocess.run([sys.executable, "manage.py", "runserver", f"0.0.0.0:{port}"])